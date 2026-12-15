import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.heterofl import HeteroFL, Layer
from fedagghub.mapping import run_mapped_round


@unittest.skipIf(np is None, "requires numpy extra")
class HeteroFLTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend
        self.backend = NumPyBackend()
        shapes = {"w": (5, 4), "b": (5,), "head": (3, 5), "bias": (3,)}
        self.state = {k: np.full(s, -3., dtype="f4") for k, s in shapes.items()}
        spec = ModelSpec("p", "net", 2, tuple(self.backend.describe(self.state)))
        self.parent = ModelState(spec, self.state)
        self.plan = RoundPlan("p0", 1, ArchitectureRelation.STRUCTURALLY_RELATED,
                              tuple(Assignment(k, spec) for k in "ab"))
        self.layers = (Layer("w", ("b",)), Layer("head", ("bias",)))
        self.rates = {"a": .5, "b": 1.}
        self.strategy = HeteroFL.prepare(self.plan, self.layers, self.rates)

    def updates(self, strategy):
        for assignment, n, value in zip(self.plan.assignments, (1, 9), (2, 10)):
            state = strategy.extract(self.parent, assignment.client_id, backend=self.backend)
            for array in state.values():
                array.fill(value)
            yield Contribution("p0", 1, assignment, n, state)

    def test_unequal_counts_and_fa03_regression(self):
        batch = tuple(self.updates(self.strategy))
        out = self.strategy.aggregate(self.parent, batch, backend=self.backend)
        model = out.result.models[0]
        np.testing.assert_array_equal(model.state["b"], [6, 6, 6, 10, 10])
        np.testing.assert_array_equal(out.contributor_counts["b"], [2, 2, 2, 1, 1])
        np.testing.assert_array_equal(out.sample_totals["b"], [10, 10, 10, 9, 9])
        self.assertEqual((out.result.total_samples, model.spec.version), (10, 3))
        weighted = run_mapped_round(self.strategy.mapped, self.parent, batch, backend=self.backend)
        self.assertAlmostEqual(weighted.result.models[0].state["b"][0], 9.2, places=5)
        np.testing.assert_array_equal(self.state["b"], -3.)

    def test_trained_rows_only(self):
        strategy = HeteroFL.prepare(self.plan, self.layers, self.rates,
                                    labels={"a": (1, 0), "b": (1,)})
        a, b = self.updates(strategy)
        a.state["head"][0] = 4
        out = strategy.aggregate(self.parent, (a, b), backend=self.backend)
        state = out.result.models[0].state
        np.testing.assert_array_equal(state["bias"], [2, 6, -3])
        np.testing.assert_array_equal(state["head"], [[4, 4, 4, -3, -3],
                                                      [6, 6, 6, 10, 10], [-3]*5])
        np.testing.assert_array_equal(out.sample_totals["bias"], [1, 10, 0])

    def test_partial_participation(self):
        a = next(self.updates(self.strategy))
        out = self.strategy.aggregate(self.parent, [a], backend=self.backend)
        np.testing.assert_array_equal(out.result.models[0].state["b"], [2, 2, 2, -3, -3])
        np.testing.assert_array_equal(out.contributor_counts["b"], [1, 1, 1, 0, 0])

    def test_convolution_and_affine_vectors(self):
        state = {**self.state, "w": np.zeros((5, 4, 3, 3)), "scale": np.ones(5)}
        spec = ModelSpec("p", "conv", 0, tuple(self.backend.describe(state)))
        plan = replace(self.plan, assignments=(Assignment("a", spec),))
        strategy = HeteroFL.prepare(plan, (Layer("w", ("b", "scale")), self.layers[-1]),
                                    {"a": .25}, global_rate=.5)
        local = strategy.extract(ModelState(spec, state), "a", backend=self.backend)
        self.assertEqual(local["w"].shape, (3, 4, 3, 3))
        self.assertEqual(local["scale"].shape, (3,))
        self.assertEqual(local["head"].shape, (3, 3))
        self.assertEqual(local["bias"].shape, (3,))

    def test_changed_rate_rejects_previous_plan(self):
        new = HeteroFL.prepare(replace(self.plan, plan_id="p1"), self.layers,
                               {"a": 1., "b": .25})
        with self.assertRaises(ValueError):
            new.aggregate(self.parent, self.updates(self.strategy), backend=self.backend)

    def test_invalid_rates(self):
        for rate in [0, -1, 1.1, True, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                HeteroFL.prepare(self.plan, self.layers, {"a": rate, "b": 1})
        with self.assertRaises(ValueError):
            HeteroFL.prepare(self.plan, self.layers, self.rates, global_rate=.5)

    def test_invalid_labels(self):
        for labels in [{}, {"a": (0,), "b": ()}, {"a": (3,), "b": (0,)},
                       {"a": (1, 1), "b": (1,)}]:
            with self.assertRaises(ValueError):
                HeteroFL.prepare(self.plan, self.layers, self.rates, labels=labels)

    def test_invalid_layout(self):
        for layers in [self.layers[::-1], self.layers[:1],
                       (Layer("w", ("bias",)), Layer("head", ("b",)))]:
            with self.assertRaises(ValueError):
                HeteroFL.prepare(self.plan, layers, self.rates)
