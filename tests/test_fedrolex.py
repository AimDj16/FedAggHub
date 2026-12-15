import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.fedrolex import Convention, FedRolex, Layer, Shortcut
from fedagghub.heterofl import HeteroFL


@unittest.skipIf(np is None, "requires numpy extra")
class RollingTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend
        self.backend = NumPyBackend()
        shapes = {"a": (5, 3), "b": (4, 5), "v": (4,), "h": (2, 4), "bias": (2,)}
        state = {k: np.full(shape, -1, dtype="f4") for k, shape in shapes.items()}
        spec = ModelSpec("p", "net", 0, tuple(self.backend.describe(state)))
        self.parent = ModelState(spec, state)
        self.layers = (Layer("a"), Layer("b", ("v",)), Layer("h", ("bias",)))
        self.rates = {"x": .5, "y": 1.}

    def plan(self, j, parent=None):
        spec = (parent or self.parent).spec
        return RoundPlan(str(j), j, ArchitectureRelation.STRUCTURALLY_RELATED,
                         tuple(Assignment(k, spec) for k in self.rates))

    def make(self, j=0, parent=None, **kw):
        return FedRolex.prepare(self.plan(j, parent), self.layers, self.rates, **kw)

    def axes(self, j, **kw):
        return {f.name: f.axes for f in self.make(j, **kw).mapped.clients[0].fields}

    def batch(self, strategy, parent):
        plan = strategy.mapped.plan
        items = []
        for a, value, n in zip(plan.assignments, (2, 8), (1, 100)):
            state = strategy.extract(parent, a.client_id, backend=self.backend)
            for x in state.values():
                x.fill(value)
            items.append(Contribution(plan.plan_id, plan.round_id, a, n, state))
        return items

    def test_prefix_and_wraparound(self):
        static = HeteroFL.prepare(self.plan(0), self.layers, self.rates)
        self.assertEqual(self.make().mapped, static.mapped)
        axes = self.axes(1)
        self.assertEqual(axes["a"], ((4, 0, 1), (0, 1, 2)))
        self.assertEqual(axes["b"], ((3, 0), (4, 0, 1)))
        self.assertEqual(axes["v"], ((3, 0),))
        self.assertEqual(axes["h"], ((0, 1), (3, 0)))
        self.assertEqual(axes["bias"], ((0, 1),))
        self.assertEqual(self.axes(20), self.axes(0))

    def test_equation_four(self):
        for j in range(20):
            axes = self.axes(j, convention="paper")
            self.assertEqual(axes["a"][0], (j % 5, (j + 1) % 5))
            self.assertEqual(axes["b"][0], (j % 4, (j + 1) % 4))
        self.assertEqual(self.axes(2, step=2), self.axes(4))

    def test_channel_coverage(self):
        for mode, size in [(Convention.PAPER, 2), (Convention.OFFICIAL, 3)]:
            selected = [self.axes(j, convention=mode)["a"][0] for j in range(5)]
            np.testing.assert_array_equal(np.bincount(np.ravel(selected)), [size]*5)

    def test_uniform_paper_and_preservation(self):
        strategy = self.make(1, convention="paper")
        batch = self.batch(strategy, self.parent)
        for order in (batch, batch[::-1]):
            out = strategy.aggregate(self.parent, order, backend=self.backend)
            self.assertIsNone(out.history)
            np.testing.assert_array_equal(out.result.models[0].state["bias"], [5, 5])
        out = strategy.aggregate(self.parent, batch[:1], backend=self.backend)
        np.testing.assert_array_equal(out.result.models[0].state["v"], [-1, 2, 2, -1])

    def test_reference_order_and_history(self):
        strategy = self.make()
        batch = self.batch(strategy, self.parent)
        for order, target in [(batch, 6), (batch[::-1], 4)]:
            out = strategy.aggregate(self.parent, order, backend=self.backend)
            self.assertEqual(out.result.models[0].state["a"][0, 0], 5)
            np.testing.assert_array_equal(out.result.models[0].state["bias"], target)
        parent = out.result.models[0]
        second = self.make(1, parent)
        batch = self.batch(second, parent)
        next_out = second.aggregate(parent, batch, backend=self.backend, history=out.history)
        np.testing.assert_allclose(next_out.result.models[0].state["bias"], 38/7)
        np.testing.assert_array_equal(out.history.counters["bias"], 3)
        with self.assertRaises(ValueError):
            second.aggregate(parent, batch, backend=self.backend)
        with self.assertRaises(ValueError):
            second.aggregate(parent, batch, backend=self.backend, history=next_out.history)

    def test_projection(self):
        state = dict(self.parent.state, proj=np.zeros((4, 3, 1, 1)))
        spec = replace(self.parent.spec, fields=tuple(self.backend.describe(state)))
        parent = ModelState(spec, state)
        strategy = self.make(1, parent, shortcuts=(Shortcut("proj", "a", "b"),))
        maps = {f.name: f.axes for f in strategy.mapped.clients[0].fields}
        self.assertEqual(maps["proj"], (maps["b"][0], maps["a"][1], (0,), (0,)))
        with self.assertRaises(ValueError):
            self.make(1, parent, shortcuts=(Shortcut("proj", "b", "a"),))

    def test_label_filter(self):
        strategy = self.make(labels={"x": (0,), "y": (1,)})
        out = strategy.aggregate(self.parent, self.batch(strategy, self.parent),
                                 backend=self.backend)
        np.testing.assert_array_equal(out.result.models[0].state["bias"], [2, 8])
        np.testing.assert_array_equal(out.history.counters["bias"], [2, 2])

    def test_configuration(self):
        for step in (True, 0, -1, .5):
            with self.assertRaises(ValueError):
                self.make(step=step)
        self.rates["x"] = .1
        with self.assertRaises(ValueError):
            self.make(convention="paper")
