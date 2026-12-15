import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from fedagghub.averaging import ClusterFedAvg, FedAvg
from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState,
    RoundPlan, run_round,
)


@unittest.skipIf(np is None, "requires numpy extra")
class AveragingTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend
        self.backend = NumPyBackend(buffers={"counter"})
        self.models = {}
        self.updates = []
        for client, key, data, n in [
            ("a", "small", [2, 8], 1), ("b", "small", [6, 0], 3),
            ("c", "deep", [100, 50, 10], 12),
        ]:
            state = {"w": np.array(data, dtype="f4"), "bias": np.array(float(n)),
                     "counter": np.array(99)}
            spec = ModelSpec(key, key, 0, tuple(self.backend.describe(state)))
            self.models[key] = ModelState(spec, {k: np.zeros_like(v) for k, v in state.items()})
            self.updates.append(Contribution("p", 0, Assignment(client, spec), n, state))
        self.plan = RoundPlan("p", 0, ArchitectureRelation.ARBITRARY,
                              tuple(u.assignment for u in self.updates))

    def execute(self, strategy, single=False, count=3):
        plan, models = self.plan, self.models
        if single:
            plan = replace(plan, assignments=plan.assignments[:2])
            models = {"small": models["small"]}
            count = 2
        return run_round(plan, models, self.updates[:count], backend=self.backend,
                         strategy=strategy(self.backend))

    def test_weighted_and_equivalent(self):
        for strategy in (FedAvg, ClusterFedAvg):
            state = self.execute(strategy, single=True).models[0].state
            np.testing.assert_array_equal(state["w"], [5, 2])
            self.assertEqual(state["w"].dtype, np.float32)
            self.assertEqual(state["bias"].shape, ())
            self.assertEqual(state["bias"].item(), 2.5)
            self.assertEqual(state["counter"].item(), 0)

    def test_isolation(self):
        a, b = self.execute(ClusterFedAvg).models
        np.testing.assert_array_equal(a.state["w"], [5, 2])
        np.testing.assert_array_equal(b.state["w"], [100, 50, 10])
        self.assertEqual(self.execute(ClusterFedAvg, count=2).inactive_model_ids, ("deep",))

    def test_mixed_sources_rejected(self):
        with self.assertRaises(ValueError):
            self.execute(FedAvg, count=1)

    def test_invalid_values(self):
        for value in (np.nan, np.inf):
            self.updates[0].state["w"][0] = value
            with self.assertRaises(ValueError):
                self.execute(ClusterFedAvg)
        with self.assertRaises(TypeError):
            list(self.backend.describe({"w": np.array(2)}))
