"""Independent numerical examples for six server rules. Requires NumPy and torch."""

from math import exp, floor, fsum, sqrt, cos, pi, isclose

import numpy as np
import torch

from fedagghub.averaging import ClusterFedAvg, FedAvg
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.backends.torch import TorchBackend
from fedagghub.core import (
    ArchitectureRelation as Relation, Assignment, Contribution, ModelSpec, ModelState,
    RoundPlan, run_round,
)
from fedagghub.feddf import Distillation, FedDF
from fedagghub.fedrolex import FedRolex
from fedagghub.heterofl import HeteroFL, Layer
from fedagghub.nefl import NeFL, Shared, Submodel


def model(backend, key, state):
    spec = ModelSpec(key, key, 0, tuple(backend.describe(state)))
    return ModelState(spec, state)


def plan(sources, keys, j=0, relation=Relation.STRUCTURALLY_RELATED):
    assignments = tuple(Assignment(str(i), sources[k].spec) for i, k in enumerate(keys))
    return RoundPlan(str(j), j, relation, assignments)


def upload(p, i, value, count):
    return Contribution(p.plan_id, p.round_id, p.assignments[i], count, value)


def weighted(grouped):
    backend = NumPyBackend()
    keys = "PPQQ" if grouped else "PPPP"
    sources = {k: model(backend, k, {"w": np.zeros(1)}) for k in keys}
    p = plan(sources, keys, relation=Relation.ARBITRARY if grouped else Relation.IDENTICAL)
    strategy = ClusterFedAvg if grouped else FedAvg
    rng = np.random.default_rng(42)
    for _ in range(32):
        values = rng.normal(size=4).tolist()
        counts = rng.integers(1, 500, size=4).tolist()
        batch = [upload(p, i, {"w": np.array([x])}, counts[i]) for i, x in enumerate(values)]
        result = run_round(p, sources, batch, backend=backend, strategy=strategy(backend))
        for m in result.models:
            ids = [i for i, k in enumerate(keys) if k == m.spec.model_id]
            expected = fsum(values[i] * counts[i] for i in ids) / sum(counts[i] for i in ids)
            np.testing.assert_allclose(m.state["w"], expected, atol=1e-12, rtol=1e-12)
    print(strategy.__name__, "32 weighted comparisons passed")


def nested(rolling):
    backend = NumPyBackend()
    layers = (Layer("input"), Layer("block"), Layer("head"))
    rates = {"0": .5, "1": .75, "2": 1.}
    for j in range(20):
        k = 5 if rolling else 4
        tensor = np.arange(k*k, dtype=float).reshape(k, k)
        state = {"input": np.zeros((k, 2)), "block": tensor, "head": np.zeros((2, k))}
        parent = model(backend, "p", state)
        p = plan({"p": parent}, "ppp", j)
        if rolling:
            method = FedRolex.prepare(p, layers, rates, convention="paper", step=1)
        else:
            method = HeteroFL.prepare(p, layers, rates)
        cells = {(u, v): [] for u in range(k) for v in range(k)}
        batch = []
        for i in range(2 + j % 2):
            ids = [((j if rolling else 0) + a) % k for a in range(floor(rates[str(i)] * k))]
            local = method.extract(parent, str(i), backend=backend)
            np.testing.assert_array_equal(local["block"], tensor[np.ix_(ids, ids)])
            for a, u in enumerate(ids):
                for b, v in enumerate(ids):
                    x = 100*i + 10*a + b + j
                    local["block"][a, b] = x
                    cells[u, v].append(x)
            batch.append(upload(p, i, local, 10**i))
        out = method.aggregate(parent, batch, backend=backend)
        expected = tensor.copy()
        for coord, values in cells.items():
            if values:
                expected[coord] = fsum(values) / len(values)
        np.testing.assert_allclose(out.result.models[0].state["block"], expected,
                                   atol=1e-12, rtol=1e-12)
    print(type(method).__name__, "20 extraction and coordinate comparisons passed")


def nefl():
    # Algorithm 2 example: submodels 1, 3 and 5 contain this optional block.
    backend = NumPyBackend()
    state = {"stem": np.zeros((5, 1)), "block": np.zeros((5, 5))}
    parent = model(backend, "p", state)
    roles = "112333455"
    p = plan({"p": parent}, "p"*len(roles))
    types = {k: Submodel(int(k)/5, {"r"} if k in "135" else set()) for k in "12345"}
    local = {k: {"step": np.zeros(1)} for k in types}
    server = NeFL(p, {"stem": Shared((0,)), "block": Shared((0, 1), "r")}, types,
                  {str(i): k for i, k in enumerate(roles)},
                  {k: tuple(backend.describe(v)) for k, v in local.items()})
    batch = []
    for i, k in enumerate(roles):
        x = server.extract(parent, local, str(i), backend=backend)
        for arr in x.values():
            arr.fill(i+1)
        batch.append(upload(p, i, x, i+1))
    out = server.aggregate(parent, local, batch, backend=backend)
    for u in range(5):
        for v in range(5):
            owners = [i+1 for i, k in enumerate(roles) if k in "135" and int(k) > max(u, v)]
            np.testing.assert_allclose(out.parent.state["block"][u, v], sum(owners)/len(owners))
    for k in types:
        members = [i+1 for i, group in enumerate(roles) if group == k]
        np.testing.assert_allclose(out.specific[k]["step"], sum(members)/len(members))
    print("NeFL 25 coordinates and 5 type-specific means passed")


def feddf():
    # Zero inputs isolate biases. For two logits the first KL gradient is p_student-p_teacher.
    backend = TorchBackend()

    def net(k, b):
        layer = torch.nn.Linear(1, 2, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.copy_(torch.tensor([b, 0.], dtype=torch.float64))
        return layer if k == "a" else torch.nn.Sequential(torch.nn.Identity(), layer)

    sources = {k: model(backend, k, net(k, 0)) for k in "ab"}
    p = plan(sources, "aab", relation=Relation.ARBITRARY)
    uploads = [upload(p, i, net(k, b), n) for i, (k, b, n) in
               enumerate([("a", 0., 1), ("a", 4., 3), ("b", -2., 9)])]
    x = torch.zeros(2, 1, dtype=torch.float64)
    target = 1 / (1 + exp(-2/3))
    logits = backend.mean_logits([u.state for u in uploads], x, 2)
    np.testing.assert_allclose(logits.softmax(1)[:, 0].numpy(), target, atol=1e-12, rtol=1e-12)
    steps = 5
    strategy = FedDF(backend, [x]*steps, class_orders={k: ("x", "y") for k in sources},
                     config=Distillation(initialisation="paper"))
    result = run_round(p, sources, uploads, backend=backend, strategy=strategy)
    for student in result.models:
        a, b = (3. if student.spec.model_id == "a" else -2.), 0.
        m = v = 0.
        for t in range(1, steps+1):
            grad = 1 / (1 + exp(b-a)) - target
            m = .9*m + .1*grad
            v = .999*v + .001*grad**2
            lr = .001 * (1 + cos(pi*(t-1)/steps)) / 2
            delta = lr * (m/(1-.9**t)) / (sqrt(v/(1-.999**t)) + 1e-8)
            a, b = a-delta, b+delta
        actual = student.state(x)[0].tolist()
        if not all(isclose(y, z, abs_tol=1e-12, rel_tol=1e-12) for y, z in zip(actual, (a, b))):
            raise AssertionError((actual, a, b))
    print("FedDF teacher probability and two five-step student outputs passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    weighted(False)
    weighted(True)
    nested(False)
    nested(True)
    nefl()
    feddf()
