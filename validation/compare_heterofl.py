"""Optional comparison against the pinned authors' src/fed.py, supplied locally."""

import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch

from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.heterofl import HeteroFL, Layer


def load_reference(path):
    data = Path(path).read_text(encoding="utf-8").rstrip("\n") + "\n"
    if hashlib.sha256(data.encode()).hexdigest() != (
        "7b2ca8fbf787cec896d0ec42269ebfdf4a9a14dfbe89a448be5e0b4c5e6c22e2"
    ):
        raise ValueError("reference differs from reviewed revision")
    config = ModuleType("config")
    config.cfg = dict(model_name="conv", model_split_mode="fix", global_model_rate=1.)
    spec = importlib.util.spec_from_file_location("reference_fed", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"config": config}):
        spec.loader.exec_module(module)
    return module


def compare(reference, seed):
    rng = np.random.default_rng(seed)
    width = [5, 8, 16][seed % 3]
    shapes = {"c.weight": (width, 3, 3, 3), "c.bias": (width,),
              "norm.weight": (width,), "norm.bias": (width,),
              "d.weight": (2 * width, width, 3, 3), "d.bias": (2 * width,),
              "head.weight": (4, 2 * width), "head.bias": (4,)}
    state = {k: rng.standard_normal(shape).astype("f4") for k, shape in shapes.items()}
    rates = [1., .5, .25, .125, .0625]
    users = [4, 2, 1] if seed % 2 else [3, 1, 4, 0, 2]
    labels = [[0, 1, 2, 3] if seed % 4 < 2 else [i % 3, (i + 1) % 3]
              for i in range(5)]
    official = reference.Federation({k: torch.tensor(v) for k, v in state.items()},
                                    rates, labels)
    local, indices = official.distribute(users)
    backend = NumPyBackend()
    model = ModelSpec("p", "conv", seed, tuple(backend.describe(state)))
    parent = ModelState(model, state)
    assignments = tuple(Assignment(str(i), model) for i in range(5))
    plan = RoundPlan(str(seed), seed, ArchitectureRelation.STRUCTURALLY_RELATED, assignments)
    strategy = HeteroFL.prepare(
        plan, (Layer("c.weight", ("c.bias", "norm.weight", "norm.bias")),
               Layer("d.weight", ("d.bias",)), Layer("head.weight", ("head.bias",))),
        {str(i): rate for i, rate in enumerate(rates)},
        labels={str(i): tuple(row) for i, row in enumerate(labels)},
    )
    updates = []
    for i, tensors in zip(users, local):
        upload = strategy.extract(parent, str(i), backend=backend)
        for key, tensor in tensors.items():
            np.testing.assert_array_equal(upload[key], tensor.numpy())
            upload[key] = rng.standard_normal(tensor.shape).astype("f4")
            tensors[key] = torch.tensor(upload[key])
        updates.append(Contribution(plan.plan_id, seed, assignments[i], 3**i, upload))
    official.combine(local, indices, users)
    result = strategy.aggregate(parent, updates, backend=backend).result.models[0].state
    error = 0.
    for key, tensor in official.global_parameters.items():
        np.testing.assert_allclose(result[key], tensor.numpy(), atol=1e-6, rtol=1e-6)
        error = max(error, float(np.abs(result[key] - tensor.numpy()).max()))
    return error


if __name__ == "__main__":
    reference = load_reference(sys.argv[1])
    errors = [compare(reference, seed) for seed in range(24)]
    print(f"24 cases passed, maximum absolute error {max(errors):.9g}")
