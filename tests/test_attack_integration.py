"""NumPy FedAvg smoke tests for the client update interface."""

import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError as exc:
    # Skip before importing the optional package. Surface broken installations.
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("requires the numpy extra") from exc

from fedagghub.averaging import FedAvg
from fedagghub.core import (
    ArchitectureRelation,
    Assignment,
    Contribution,
    ModelSpec,
    ModelState,
    RoundPlan,
    run_round,
)
from attacks import build_attack


class AttackIntegrationTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend

        self.backend = NumPyBackend(buffers={"counter"})
        self.models = {}
        self.updates = []
        for client, key, data, n in [
            ("a", "small", [2.0, 8.0], 1),
            ("b", "small", [6.0, 0.0], 3),
            ("c", "deep", [100.0, 50.0, 10.0], 12),
        ]:
            state = {
                "w": np.array(data, dtype="f4"),
                "bias": np.array(float(n)),
                "counter": np.array(99),
            }
            spec = ModelSpec(key, key, 0, tuple(self.backend.describe(state)))
            self.models[key] = ModelState(
                spec, {k: np.zeros_like(v) for k, v in state.items()}
            )
            self.updates.append(
                Contribution("p", 0, Assignment(client, spec), n, state)
            )
        self.plan = RoundPlan(
            "p", 0, ArchitectureRelation.ARBITRARY,
            tuple(u.assignment for u in self.updates),
        )

    def _single_arch_plan(self, count):
        """Plan restricted to the first ``count`` contributions (all small)."""
        plan = replace(self.plan, assignments=self.plan.assignments[:count])
        models = {"small": self.models["small"]}
        return plan, models

    def _apply_model_attack(self, attack, index, count):
        """Return the first ``count`` contributions with ``attack`` applied to ``index``."""
        original = self.updates[index]
        poisoned = replace(original, state=attack.poison_update(original.state))
        batch = list(self.updates[:count])
        batch[index] = poisoned
        return batch

    def test_clean_round_contract(self):
        """Independent oracle for counts 1 and 3 and the server-owned counter."""
        plan, models = self._single_arch_plan(count=2)
        result = run_round(
            plan, models, self.updates[:2],
            backend=self.backend, strategy=FedAvg(self.backend),
        )
        model, = result.models
        expected = {"w": np.array([5, 2], dtype="f4"),
                    "bias": np.array(2.5), "counter": np.array(0)}
        self.assertEqual(set(model.state), set(expected))
        for key, value in expected.items():
            np.testing.assert_array_equal(model.state[key], value, strict=True)
            for update in self.updates[:2]:
                self.assertFalse(np.shares_memory(model.state[key], update.state[key]))
        self.assertEqual(result.total_samples, 4)
        self.assertEqual(result.contributor_ids, ("a", "b"))
        self.assertEqual(model.spec.version, 1)

    def _baseline(self):
        plan, models = self._single_arch_plan(count=2)
        return run_round(
            plan, models, self.updates[:2],
            backend=self.backend, strategy=FedAvg(self.backend),
        ).models[0].state

    def test_scaling_attack_changes_aggregated_model(self) -> None:
        plan, models = self._single_arch_plan(count=2)
        baseline = self._baseline()
        attack = build_attack(
            "scaling", factor=10.0, client_id=0, seed=0, dataset_id="toy"
        )
        attacked = run_round(
            plan, models, self._apply_model_attack(attack, index=0, count=2),
            backend=self.backend, strategy=FedAvg(self.backend),
        ).models[0].state
        self.assertFalse(np.array_equal(baseline["w"], attacked["w"]))

    def test_gaussian_attack_changes_aggregated_model(self) -> None:
        plan, models = self._single_arch_plan(count=2)
        baseline = self._baseline()
        attack = build_attack(
            "gaussian", sigma=1.0, client_id=0, seed=42, dataset_id="toy"
        )
        attacked = run_round(
            plan, models, self._apply_model_attack(attack, index=0, count=2),
            backend=self.backend, strategy=FedAvg(self.backend),
        ).models[0].state
        self.assertFalse(np.array_equal(baseline["w"], attacked["w"]))

    def test_sign_flipping_attack_changes_aggregated_model(self) -> None:
        plan, models = self._single_arch_plan(count=2)
        baseline = self._baseline()
        attack = build_attack(
            "sign_flipping", client_id=0, seed=0, dataset_id="toy"
        )
        attacked = run_round(
            plan, models, self._apply_model_attack(attack, index=0, count=2),
            backend=self.backend, strategy=FedAvg(self.backend),
        ).models[0].state
        self.assertFalse(np.array_equal(baseline["w"], attacked["w"]))

    def test_data_poisoning_does_not_change_update_path(self) -> None:
        plan, models = self._single_arch_plan(count=2)
        baseline = self._baseline()
        attack = build_attack(
            "label_flipping_targeted",
            source_class_index=1,
            target_class_index=0,
            poison_fraction=1.0,
            client_id=0,
            seed=0,
            num_classes=2,
        )
        original = self.updates[0]
        unchanged = attack.poison_update(original.state)
        np.testing.assert_array_equal(unchanged["w"], original.state["w"])
        same_updates = [
            replace(original, state=unchanged),
            self.updates[1],
        ]
        result = run_round(
            plan, models, same_updates,
            backend=self.backend, strategy=FedAvg(self.backend),
        ).models[0].state
        np.testing.assert_array_equal(result["w"], baseline["w"])


if __name__ == "__main__":
    unittest.main()
