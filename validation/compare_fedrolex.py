"""Exercise the pinned ResnetServerRoll with synthetic multi-round uploads."""

import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.fedrolex import FedRolex, Layer, Shortcut


def load_reference(path):
    data = Path(path).read_text(encoding="utf-8").rstrip() + "\n"
    if hashlib.sha256(data.encode()).hexdigest() != (
        "a92430616ac1e7183128d0c887576966762f222e28707395ac44194ddb1414bc"
    ):
        raise ValueError("reference differs from reviewed revision")
    ray = ModuleType("ray")
    ray.get = lambda value: value
    spec = importlib.util.spec_from_file_location("reference_server", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"ray": ray}):
        spec.loader.exec_module(module)
    return module.ResnetServerRoll


def compare(server, width, restricted):
    rng = np.random.default_rng(width)
    torch.manual_seed(width)
    net = nn.Module()
    net.conv1 = nn.Conv2d(3, width, 3, bias=False)
    net.bn = nn.BatchNorm2d(width, track_running_stats=False)
    net.block = nn.Module()
    net.block.conv1 = nn.Conv2d(width, 2 * width, 3, bias=False)
    net.block.conv2 = nn.Conv2d(2 * width, 2 * width, 3, bias=False)
    net.block.shortcut = nn.Conv2d(width, 2 * width, 1, bias=False)
    net.linear = nn.Linear(2 * width, 4)
    rates = [1., .5, .25, .125]
    labels = [[i % 3, (i + 1) % 3] if restricted else list(range(4)) for i in range(4)]
    cfg = dict(model_split_mode="fix", global_model_rate=1., overlap=None, weighting="avg")
    ref = server(net, rates, {"label_split": labels}, cfg)
    backend = NumPyBackend()
    state = {k: v.numpy().copy() for k, v in net.state_dict().items()}
    parent = ModelState(ModelSpec("p", "res", 0, tuple(backend.describe(state))), state)
    worst = 0.
    history = None
    for j in range(20):
        users = [2, 3, 1] if j % 2 else [3, 0, 2, 1]
        local, indices = ref.distribute(users)
        assignments = tuple(Assignment(str(i), parent.spec) for i in range(4))
        plan = RoundPlan(str(j), j, ArchitectureRelation.STRUCTURALLY_RELATED, assignments)
        strategy = FedRolex.prepare(
            plan, (Layer("conv1.weight", ("bn.weight", "bn.bias")),
                   Layer("block.conv1.weight"), Layer("block.conv2.weight"),
                   Layer("linear.weight", ("linear.bias",))),
            {str(i): r for i, r in enumerate(rates)},
            shortcuts=(Shortcut("block.shortcut.weight", "block.conv1.weight",
                                "block.conv2.weight"),),
            labels={str(i): tuple(row) for i, row in enumerate(labels)},
        )
        updates = []
        for i, tensors, idx in zip(users, local, indices):
            upload = strategy.extract(parent, str(i), backend=backend)
            maps = {f.name: f.axes for f in strategy.mapped.clients[i].fields}
            for key, tensor in tensors.items():
                axes = idx[key] if isinstance(idx[key], tuple) else (idx[key],)
                for dim, axis in enumerate(axes):
                    np.testing.assert_array_equal(maps[key][dim], axis.numpy())
                np.testing.assert_allclose(upload[key], tensor.numpy(), atol=1e-6, rtol=1e-6)
                upload[key] = rng.standard_normal(tensor.shape).astype("f4")
                tensors[key] = torch.tensor(upload[key])
            updates.append(Contribution(plan.plan_id, j, assignments[i], 5**i, upload))
        ref.step(local, indices, users)
        out = strategy.aggregate(parent, updates, backend=backend, history=history)
        parent, history = out.result.models[0], out.history
        for key, values in history.counters.items():
            np.testing.assert_array_equal(values, ref.tmp_counts[key].numpy())
        for key, tensor in net.state_dict().items():
            np.testing.assert_allclose(parent.state[key], tensor.numpy(), atol=1e-6, rtol=1e-6)
            worst = max(worst, float(np.max(np.abs(parent.state[key] - tensor.numpy()))))
    return worst


if __name__ == "__main__":
    server = load_reference(sys.argv[1])
    errors = [compare(server, w, mask) for w in (5, 8, 16) for mask in (False, True)]
    print(f"120 rounds passed, maximum absolute error {max(errors):.9g}")
