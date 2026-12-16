"""Run against the current checkout with NumPy and PyTorch installed. Synthetic data only.
Use python validation/check_method_examples.py without -O. No repository edits or network access.
"""
from importlib.metadata import version
from pathlib import Path
import tomllib

import numpy as np
import torch
from fedagghub.core import (ArchitectureRelation as R, Assignment, Contribution,
                            ModelSpec, ModelState, RoundPlan, run_round)
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.backends.torch import TorchBackend
from fedagghub.averaging import FedAvg, ClusterFedAvg
from fedagghub.heterofl import HeteroFL, Layer
from fedagghub.fedrolex import FedRolex
from fedagghub.nefl import NeFL, Submodel, Shared
from fedagghub.feddf import FedDF, Distillation

if not __debug__:
    raise RuntimeError("Enable Python assertions (omit -O and -OO)")
with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as config:
    expected = tomllib.load(config)["project"]["version"]
installed = version("fedagghub")
if installed != expected:
    raise RuntimeError(f"Expected fedagghub {expected} from this checkout, found {installed}")
print(f"FedAggHub {installed} matches this checkout")
torch.set_num_threads(1)
torch.manual_seed(42)
backend = NumPyBackend()


def source(state, key="P", adapter=backend):
    return ModelState(ModelSpec(key, "net", 0, tuple(adapter.describe(state))), state)


def plan(models, j=0):
    return RoundPlan(str(j), j, R.STRUCTURALLY_RELATED,
                     tuple(Assignment(str(i), m.spec) for i, m in enumerate(models)))


def upload(p, i, state, n=1):
    return Contribution(p.plan_id, p.round_id, p.assignments[i], n, state)


def weighted(keys, values, counts, strategy, dtype="f8"):
    models = {k: source({"w": np.zeros(1, dtype)}, k) for k in keys}
    p = plan([models[k] for k in keys])
    batch = [upload(p, i, {"w": np.array([v], dtype)}, counts[i]) for i, v in enumerate(values)]
    out = run_round(p, models, batch, backend=backend, strategy=strategy(backend))
    return [m.state["w"].item() for m in out.models]


assert weighted("PP", [2, 10], [1, 3], FedAvg) == [8]
assert weighted("PPQ", [2, 10, 20], [1, 3, 1], ClusterFedAvg) == [8, 20]
print("FedAvg 8 and ClusterFedAvg [8, 20] with the same architecture ID")
print("Cancellation stress test", [weighted("PPP", v, [1]*3, FedAvg, "f4")
      for v in ([1e20, -1e20, 3], [1e20, 3, -1e20])])

parent = source({"a": np.zeros((4, 1)), "b": np.zeros((4, 4)), "h": np.zeros((2, 4))})
layers = (Layer("a"), Layer("b"), Layer("h"))
p = plan([parent]*2)
s = HeteroFL.prepare(p, layers, {"0": .5, "1": 1.})
items = []
for i, v in enumerate([2, 10]):
    x = s.extract(parent, str(i), backend=backend)
    for arr in x.values():
        arr.fill(v)
    items.append(upload(p, i, x, 1 + 2*i))
o = s.aggregate(parent, items, backend=backend)
np.testing.assert_array_equal(o.result.models[0].state["a"][:, 0], [6, 6, 10, 10])
print("HeteroFL shared row 6, outer row 10")

for method, options in [(HeteroFL, {}), (FedRolex, {"convention": "paper"}),
                        (FedRolex, {"convention": "official"})]:
    hits = np.zeros((4, 4), int)
    for j in range(4):
        st = method.prepare(plan([parent], j), layers, {"0": .5}, **options)
        axes = next(f.axes for f in st.mapped.clients[0].fields if f.name == "b")
        hits[np.ix_(*axes)] += 1
    print(method.__name__, options, hits.tolist())
    assert np.count_nonzero(hits) == (4 if method is HeteroFL else 12)

p = plan([parent]*2)
s = FedRolex.prepare(p, layers, {"0": .5, "1": 1.})
for order, target in [(items, 22/3), (items[::-1], 14/3)]:
    y = s.aggregate(parent, order, backend=backend).result.models[0].state
    np.testing.assert_allclose(y["h"][0, 0], target, rtol=1e-6)
print("FedRolex classifier order", 22/3, 14/3)

parent = source({"stem": np.zeros((4, 1)), "res": np.full((4, 4), 9.)})
p = plan([parent]*3)
types = {"s": Submodel(.5), "l": Submodel(1., {"r"})}
states = {k: {"bn": np.zeros(n)} for k, n in [("s", 2), ("l", 4)]}
schemas = {k: tuple(backend.describe(v)) for k, v in states.items()}
for zero in [False, True]:
    s = NeFL(p, {"stem": Shared((0,)), "res": Shared((0, 1), "r")}, types,
             {"0": "s", "1": "s", "2": "l"}, schemas, official_zeroing=zero)
    uploads = []
    for i, v in enumerate([2, 4, 12]):
        x = s.extract(parent, states, str(i), backend=backend)
        for arr in x.values():
            arr.fill(v)
        uploads.append(upload(p, i, x))
    o = s.aggregate(parent, states, uploads, backend=backend)
    np.testing.assert_array_equal(o.parent.state["stem"][:, 0], [6, 6, 12, 12])
    np.testing.assert_array_equal(o.specific["s"]["bn"], 3)
    z = s.aggregate(parent, states, uploads[:2], backend=backend)
    assert np.count_nonzero(z.parent.state["res"] == 0) == (4 if zero else 0)
    print("NeFL zeroing", zero, z.parent.state["res"].tolist())

tb = TorchBackend()
def net(key, value):
    m = torch.nn.Linear(1, 2)
    with torch.no_grad():
        m.weight.zero_()
        m.bias.copy_(torch.tensor([value, 0.]))
    return m if key == "A" else torch.nn.Sequential(torch.nn.Identity(), m)

sources = {}
for key in "AB":
    m = net(key, 0.)
    sources[key] = ModelState(ModelSpec(key, key, 0, tuple(tb.describe(m))), m)
p = RoundPlan("df", 0, R.ARBITRARY, tuple(Assignment(str(i), sources[k].spec)
                                          for i, k in enumerate("AAB")))
us = [upload(p, i, net(k, v), n) for i, (k, v, n) in enumerate(
    [("A", 0., 1), ("A", 4., 3), ("B", -2., 1)])]
x = torch.ones((2, 1))
probs = tb.mean_logits([u.state for u in us], x, 2).softmax(1)[0]
torch.testing.assert_close(probs, torch.tensor([.6607564, .3392436]))
for mode, v in [("paper", 3.), ("official", 2.)]:
    cfg = Distillation(initialisation=mode)
    init = tb.initialise(net("A", 0.), us[:2], cfg)
    assert init.bias[0].item() == v
    strat = FedDF(tb, [x], class_orders={k: ("a", "b") for k in "AB"}, config=cfg)
    out = run_round(p, sources, us, backend=tb, strategy=strat)
    print("FedDF", mode, v, probs.tolist(), [m.state(x)[0].tolist() for m in out.models])
print("All assertions passed.")
