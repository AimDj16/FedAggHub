"""Compare with the reviewed NeFL ResNet extraction and NeFedAvg routines."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.nefl import NeFL, Shared, Submodel


def load(path, digest):
    data = path.read_text(encoding="utf8").rstrip() + "\n"
    if sha256(data.encode()).hexdigest() != digest:
        raise ValueError(f"unexpected reference revision for {path}")
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensors(state):
    return {k: torch.tensor(v) for k, v in state.items()}


def compare(avg, extract, seed):
    rng = np.random.default_rng(seed)
    width = (5, 8)[seed % 2]
    rates = [[.25, .5, 1.], [1., 1., 1.], [.25, .5, 1.]][seed % 3]
    enabled = [True, True, True] if seed % 3 == 0 else [False, False, True]
    args = SimpleNamespace(num_models=3, ps=rates, s2D=[[[[True, b]]] for b in enabled])
    counter = "bn1.num_batches_tracked"
    backend = NumPyBackend(buffers={counter})
    block = "layer1.1.conv1.weight"
    base = "layer1.0.conv1.weight"
    layout = {"conv1.weight": Shared((0,)), base: Shared((0, 1)),
              block: Shared((0, 1), "extra"), "fc.weight": Shared((1,)), "fc.bias": Shared()}
    shapes = [(width, 3, 3, 3), (width, width, 3, 3), (width, width, 3, 3), (3, width), (3,)]
    state = {k: rng.standard_normal(s).astype("f4") for k, s in zip(layout, shapes)}
    spec = ModelSpec("global", "res", seed, tuple(backend.describe(state)))
    parent = ModelState(spec, state)
    types, specific, bn, steps = {}, {}, [], []
    for i, rate in enumerate(rates):
        types[str(i)] = Submodel(rate, {"extra"} if enabled[i] else set())
        size = ceil(width * rate)
        norm = {"bn1.weight": np.ones(size, "f4"), "bn1.running_mean": np.zeros(size, "f4"),
                counter: np.array(2, dtype="i8")}
        step = {"layer1.0.step": np.array([i + 1.], dtype="f4")}
        specific[str(i)] = {**norm, **step}
        bn.append(tensors(norm))
        steps.append(tensors(step))
    users = [[0, 0, 1, 2], [0, 1, 1], [2, 2], [0, 0]][seed // 3 % 4]
    clients = tuple(Assignment(str(j), spec) for j in range(len(users)))
    plan = RoundPlan(str(seed), seed, ArchitectureRelation.STRUCTURALLY_RELATED, clients)
    assignment = {str(j): str(i) for j, i in enumerate(users)}
    schemas = {k: tuple(backend.describe(v)) for k, v in specific.items()}
    strategy = NeFL(plan, layout, types, assignment, schemas, official_zeroing=True)
    global_state = tensors({**state, **specific["2"]})
    net = SimpleNamespace(state_dict=lambda: global_state)
    weights = [[global_state, 2]]
    updates = []
    for j, i in enumerate(users):
        local = strategy.extract(parent, specific, str(j), backend=backend)
        ref = extract(net, bn, steps, rates[i], i)
        if not enabled[i]:
            del ref[block]  # Masked blocks are not transmitted by FedAggHub.
        if set(local) != set(ref):
            raise AssertionError("extraction keys differ")
        for name, value in local.items():
            np.testing.assert_array_equal(value, ref[name].numpy())
            value[...] = j + 1 if name == counter else rng.standard_normal(value.shape)
        weights.append([tensors(local), i])
        updates.append(Contribution(str(seed), seed, clients[j], 7**j, local))
    shared, norm, step = avg(weights, bn, steps, args,
                             ["conv1.weight", "fc.weight", "fc.bias"], [base, block])
    out = strategy.aggregate(parent, specific, updates, backend=backend)
    errors = []
    for ours, theirs in [(out.parent.state, shared)] + [
            (out.specific[str(i)], {**norm[i], **step[i]}) for i in range(3)]:
        for k, value in ours.items():
            expected = theirs[k].numpy()
            np.testing.assert_allclose(value, expected, atol=1e-6, rtol=1e-6)
            errors.append(float(np.max(np.abs(value - expected))))
    safe = NeFL(plan, layout, types, assignment, schemas).aggregate(
        parent, specific, updates, backend=backend)
    differs = not np.array_equal(safe.parent.state[block], out.parent.state[block])
    if differs:
        np.testing.assert_array_equal(safe.parent.state[block], state[block])
        if 2 in users or all(enabled):
            raise AssertionError("unexpected difference on a trained block")
    return max(errors), differs


if __name__ == "__main__":
    root = Path(sys.argv[1])
    avg = load(root / "NeFedAvg.py",
               "853f5af6affe1c4ee02e6ecd51b266e9fe70b4c2162af37d8075ecc36fa458f3")
    util = load(root / "util.py",
                "016efd68adab4ec017ca9e59cd89db243a5476e35a8a387d7f4109e7e4336293")
    results = [compare(avg.NeFedAvg, util.extract_submodel_weight_from_globalM, i)
               for i in range(36)]
    print("36 cases passed. Max error", max(x for x, _ in results),
          "Preservation differences", sum(y for _, y in results))
