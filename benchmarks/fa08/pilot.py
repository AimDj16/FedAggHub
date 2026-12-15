"""FA-08A CPU integration pilot. Only reads the first 1,000 training records."""
import csv
import hashlib
import sys
import tarfile
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from fedagghub.averaging import ClusterFedAvg, FedAvg
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.backends.torch import TorchBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                            ModelSpec, ModelState, RoundPlan, run_round)
from fedagghub.feddf import FedDF
from fedagghub.fedrolex import FedRolex
from fedagghub.heterofl import HeteroFL, Layer
from fedagghub.nefl import NeFL, Shared, Submodel

DIGEST = "1c5f9ea0fc1111d586f29115efd3db25eecf7db27b29aaebbe84721446b052cc"
GROUPS = dict(enumerate("ssslll"))
LAYERS = (Layer("stem.weight", ("stem.bias",)), Layer("head.weight", ("head.bias",)))
LAYOUT = {"stem.weight": Shared((0,)), "stem.bias": Shared((0,)),
          "head.weight": Shared((1,)), "head.bias": Shared(),
          "block.weight": Shared((0, 1), "r"), "block.bias": Shared((0,), "r")}
TYPES = {"s": Submodel(.5), "l": Submodel(1., {"r"})}


def data(path):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name == "cifar-10-batches-bin/data_batch_1.bin" and member.isfile():
                raw = archive.extractfile(member).read(3073000)
                break
        else:
            raise ValueError("Missing binary training batch")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected training records")
    rows = np.frombuffer(raw, dtype="u1").reshape(1000, 3073)
    if len(set(row[1:].tobytes() for row in rows)) != len(rows):
        raise ValueError("Repeated image")
    x = torch.tensor(rows[:, 1:], dtype=torch.float32).reshape(-1, 3, 32, 32)
    return nn.functional.avg_pool2d(x / 127.5 - 1, 4).flatten(1), torch.tensor(rows[:, 0], dtype=torch.long)


class Net(nn.Module):
    def __init__(self, width, residual=False):
        super().__init__()
        self.stem = nn.Linear(192, width)
        self.head = nn.Linear(width, 10)
        if residual:
            self.block = nn.Linear(width, width)
            self.step = nn.Parameter(torch.ones(1))

    def forward(self, x):
        h = self.stem(x).relu()
        if hasattr(self, "block"):
            h = h + self.step * self.block(h).relu()
        return self.head(h)


def arrays(model):
    return {k: v.numpy().copy() for k, v in model.state_dict().items()}


def network(state):
    if isinstance(state, nn.Module):
        return deepcopy(state)
    net = Net(len(state["stem.bias"]), "block.weight" in state)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return net


def train(state, x, y):
    net = network(state).train()
    optimiser = torch.optim.SGD(net.parameters(), lr=.1)
    for a, b in zip(x.split(25), y.split(25), strict=True):
        optimiser.zero_grad()
        loss = nn.functional.cross_entropy(net(a), b)
        if not loss.isfinite():
            raise ArithmeticError("Non-finite loss")
        loss.backward()
        optimiser.step()
    return net


@torch.no_grad()
def scores(state, x, y):
    logits = network(state).eval()(x)
    if not logits.isfinite().all():
        raise ArithmeticError("Non-finite predictions")
    matrix = torch.bincount(10*y + logits.argmax(1), minlength=100).reshape(10, 10)
    hits = matrix.diag()
    f1 = 2*hits / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return f"{hits.sum().item()/len(y):.6f}", f"{f1.mean().item():.6f}"


def experiment(method, seed, x, y, writer):
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(y))
    clients = order[:600].reshape(6, 100)
    ref, dev = order[600:800], order[800:]
    df = method is FedDF
    nested = method is NeFL
    grouped = method in (ClusterFedAvg, FedDF)
    backend = TorchBackend() if df else NumPyBackend()
    full = arrays(Net(32, nested))
    specific = {"s": {}, "l": {"step": full.pop("step")}} if nested else {}
    initial = {"parent": full}
    if grouped:
        small = {k: v[:, :16] if k == "head.weight" else v[:16] for k, v in full.items()}
        initial = {"s": small, "l": full}
    models = {}
    for key, state in initial.items():
        payload = network(state) if df else state
        spec = ModelSpec(key, key, 0, tuple(backend.describe(payload)))
        models[key] = ModelState(spec, payload)
    keys = [group if grouped else "parent" for group in GROUPS.values()]
    for j in range(11):
        for key, model in models.items():
            state = model.state | specific["l"] if nested else model.state
            metrics = scores(state, x[dev], y[dev])
            writer.writerow([method.__name__, seed, j, key, *metrics])
        if j == 10:
            break
        assignments = tuple(Assignment(str(i), models[k].spec) for i, k in enumerate(keys))
        plan = RoundPlan(str(j), j, ArchitectureRelation.STRUCTURALLY_RELATED, assignments)
        if nested:
            schemas = {k: tuple(backend.describe(v)) if v else () for k, v in specific.items()}
            strategy = NeFL(plan, LAYOUT, TYPES, {str(i): g for i, g in GROUPS.items()}, schemas)
        elif method in (HeteroFL, FedRolex):
            rates = {str(i): .5 if g == "s" else 1. for i, g in GROUPS.items()}
            options = {"convention": "paper"} if method is FedRolex else {}
            strategy = method.prepare(plan, LAYERS, rates, **options)
        elif df:
            labels = tuple(map(str, range(10)))
            strategy = FedDF(backend, list(x[ref].split(50)), class_orders={k: labels for k in models})
        else:
            strategy = method(backend)
        updates = []
        for i, ids in enumerate(clients):
            model = models[keys[i]]
            if nested:
                state = strategy.extract(model, specific, str(i), backend=backend)
            elif method in (HeteroFL, FedRolex):
                state = strategy.extract(model, str(i), backend=backend)
            else:
                state = model.state
            local = train(state, x[ids], y[ids])
            updates.append(Contribution(str(j), j, assignments[i], len(ids), local if df else arrays(local)))
        if nested:
            result = strategy.aggregate(models["parent"], specific, updates, backend=backend)
            models, specific = {"parent": result.parent}, result.specific
        elif method in (HeteroFL, FedRolex):
            out = strategy.aggregate(models["parent"], updates, backend=backend).result
            models = {"parent": out.models[0]}
        else:
            out = run_round(plan, models, updates, backend=backend, strategy=strategy)
            models = {m.spec.model_id: m for m in out.models}
        if set(models) != set(initial):
            raise RuntimeError("Unexpected model set")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y = data(sys.argv[1])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["method", "seed", "round", "model", "accuracy", "macro_f1"])
    for seed in (42, 137, 211):
        for method in (FedAvg, ClusterFedAvg, HeteroFL, FedRolex, NeFL, FedDF):
            experiment(method, seed, x, y, writer)
