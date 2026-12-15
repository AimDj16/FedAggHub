"""Compare selected unmodified routines from the pinned EPFL FedDF checkout."""

import ast
import copy
import hashlib
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from fedagghub.backends.torch import TorchBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution, ModelSpec,
                            ModelState, RoundPlan, run_round)
from fedagghub.feddf import Distillation, FedDF


def reference(root):
    # Compile only these definitions to avoid the repository's distributed runtime.
    scope = {"copy": copy, "torch": torch, "F": F}
    files = [
        ("utils/module_state.py", "27b1bdd5b913ef77dc3a5ea18267ef0c888a081ed0e7ccaa5fcce2e655032350",
         "ModuleState", ()),
        ("aggregation/fedavg.py", "34db520768e7ac304c3e5ee3f3239bb0f20100f312c3ca1abc4b456840e98ecb",
         "_fedavg", ()),
        ("aggregation/adv_knowledge_transfer.py", "0fce43625f20cb9dd0e2d994483d79e87e27bc06165fd91e4e0248ccac9380cc",
         "BaseKTSolver", ("__init__", "divergence")),
        ("aggregation/noise_knowledge_transfer.py", "a4383d45112beccfd6d7fe79b75609dadeb981aaa33b8f6cd1737073b5bb4a97",
         "NoiseKTSolver", ("update_student",)),
    ]
    for path, digest, name, methods in files:
        data = (root / path).read_text(encoding="utf8").rstrip() + "\n"
        if hashlib.sha256(data.encode()).hexdigest() != digest:
            raise ValueError(f"unexpected reference revision for {path}")
        tree = ast.parse(data)
        tree.body = [node for node in tree.body if getattr(node, "name", None) == name]
        if methods:
            cls = tree.body[0]
            cls.body = [n for n in cls.body if getattr(n, "name", None) in methods]
        exec(compile(tree, path, "exec"), scope)
    return scope


class Upload:
    def __init__(self, model):
        self.state = model.state_dict()

    def unpack(self, values):
        for dest, src in zip(values, self.state.values(), strict=True):
            dest.copy_(src)


class Trace(TorchBackend):
    def __init__(self):
        super().__init__()
        self.starts = []
        self.targets = []

    def initialise(self, source, uploads, config):
        model = super().initialise(source, uploads, config)
        self.starts.append(copy.deepcopy(model.state_dict()))
        return model

    def mean_logits(self, teachers, inputs, classes):
        result = super().mean_logits(teachers, inputs, classes)
        self.targets.append(result)
        return result


def compare(ref, seed):
    torch.manual_seed(seed)
    backend = Trace()
    constructors = {
        "a": lambda: nn.Sequential(nn.Linear(4, 3)),
        "b": lambda: nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)),
    }
    keys = ("aaa", "aba", "abba")[seed % 3]
    sources = {}
    for k in dict.fromkeys(keys):
        model = constructors[k]()
        spec = ModelSpec(k, k, 0, tuple(backend.describe(model)))
        sources[k] = ModelState(spec, model)
    clients = tuple(Assignment(str(i), sources[k].spec) for i, k in enumerate(keys))
    plan = RoundPlan("p", 0, ArchitectureRelation.ARBITRARY, clients)
    uploads = [Contribution("p", 0, clients[i], 3**i, constructors[k]()) for i, k in enumerate(keys)]
    teachers = [u.state.eval() for u in uploads]
    batches = [torch.randn(7, 4) * (100 if seed % 2 else 1) for _ in range(1 + seed % 5)]
    cfg = Distillation(initialisation="official", temperature=(1., 2.)[seed % 2])
    strategy = FedDF(backend, batches, class_orders={k: ("x", "y", "z") for k in sources},
                     config=cfg)
    out = run_round(plan, sources, uploads, backend=backend, strategy=strategy)
    errors = [0., 0., 0.]

    def check(stage, x, y):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)
        errors[stage] = max(errors[stage], (x - y).abs().max().item())

    for index, model in enumerate(out.models):
        k = model.spec.model_id
        group = {i: Upload(u.state) for i, u in enumerate(uploads) if keys[i] == k}
        start = ref["_fedavg"](dict(enumerate(keys)), len(group), group, {k: constructors[k]()})
        student = constructors[k]()
        student.load_state_dict(start.state_dict())
        for name, tensor in student.state_dict().items():
            check(0, tensor, backend.starts[index][name])
        solver = ref["BaseKTSolver"](cfg.temperature, 0)
        original = solver.divergence

        def capture(scores, logits):
            check(1, logits, backend.targets[j])
            return original(scores, logits)

        solver.divergence = capture
        opt = torch.optim.Adam(student.parameters(), lr=cfg.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches))
        for j, batch in enumerate(batches):
            with torch.no_grad():
                logits = [teacher(batch) for teacher in teachers]
            ref["NoiseKTSolver"].update_student(
                [(student(batch), None)] * len(teachers), solver, student,
                teachers, opt, logits, "avg_logits")
            scheduler.step()
        for name, tensor in student.state_dict().items():
            check(2, tensor, model.state.state_dict()[name])
    return errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    routines = reference(Path(sys.argv[1]) / "pcode")
    cases = [compare(routines, seed) for seed in range(30)]
    print("30 cases passed. Max errors (initial, mean logits, final):",
          [max(values) for values in zip(*cases)])
