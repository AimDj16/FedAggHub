"""Tests for the Gaussian-noise model-poisoning attack."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    # Skip before importing the optional package. Surface broken installations.
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("requires the numpy extra") from exc

from attacks import build_attack
from attacks.model_poisoning.gaussian import GaussianAttack


class GaussianTests(unittest.TestCase):
    def _update(self):
        return {
            "w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "b": np.array([0.5, -0.5], dtype=np.float32),
        }

    def test_noise_is_added(self) -> None:
        attack = GaussianAttack(sigma=0.1, client_id=0, seed=1)
        update = self._update()
        out = attack.poison_update(update)
        self.assertEqual(set(out.keys()), set(update.keys()))
        self.assertEqual(out["w"].shape, update["w"].shape)
        self.assertFalse(np.array_equal(out["w"], update["w"]))
        self.assertEqual(out["w"].dtype, np.float32)

    def test_sigma_zero_is_a_noop(self) -> None:
        attack = GaussianAttack(sigma=0.0, client_id=0, seed=1)
        update = self._update()
        out = attack.poison_update(update)
        np.testing.assert_array_equal(out["w"], update["w"])
        np.testing.assert_array_equal(out["b"], update["b"])

    def test_deterministic_across_calls_same_seed(self) -> None:
        a1 = GaussianAttack(sigma=0.5, client_id=3, seed=42)
        a2 = GaussianAttack(sigma=0.5, client_id=3, seed=42)
        update = self._update()
        np.testing.assert_array_equal(
            a1.poison_update(update)["w"], a2.poison_update(update)["w"]
        )

    def test_different_client_gives_different_noise(self) -> None:
        a1 = GaussianAttack(sigma=0.5, client_id=0, seed=42)
        a2 = GaussianAttack(sigma=0.5, client_id=1, seed=42)
        update = self._update()
        self.assertFalse(
            np.array_equal(a1.poison_update(update)["w"], a2.poison_update(update)["w"])
        )

    def test_caller_arrays_are_not_mutated(self) -> None:
        attack = GaussianAttack(sigma=1.0, client_id=0, seed=0)
        update = self._update()
        snapshot = {k: v.copy() for k, v in update.items()}
        attack.poison_update(update)
        for k in update:
            np.testing.assert_array_equal(update[k], snapshot[k])

    def test_integer_buffers_are_skipped_not_rejected(self) -> None:
        attack = GaussianAttack(sigma=1.0, client_id=0, seed=0)
        update = {
            "w": np.array([1.0, 2.0], dtype=np.float32),
            "counter": np.array(7, dtype=np.int64),
        }
        out = attack.poison_update(update)
        # w changed, counter preserved exactly
        self.assertFalse(np.array_equal(out["w"], update["w"]))
        self.assertEqual(int(out["counter"]), 7)
        self.assertEqual(out["counter"].dtype, np.int64)
        # Plan recorded the skip for audit
        self.assertEqual(attack.last_plan.skipped_names, ("counter",))

    def test_rejects_non_mapping(self) -> None:
        attack = GaussianAttack(sigma=1.0, client_id=0, seed=0)
        with self.assertRaises(TypeError):
            attack.poison_update([1.0, 2.0])
        with self.assertRaises(TypeError):
            attack.poison_update({"w": [1.0, 2.0]})

    def test_invalid_sigma_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GaussianAttack(sigma=-0.1, client_id=0)
        with self.assertRaises(ValueError):
            GaussianAttack(sigma=float("nan"), client_id=0)
        with self.assertRaises(ValueError):
            GaussianAttack(sigma=float("inf"), client_id=0)

    def test_built_through_registry(self) -> None:
        attack = build_attack("gaussian", sigma=0.25, client_id=2, seed=9)
        self.assertIsInstance(attack, GaussianAttack)
        attack.poison_update(self._update())
        info = attack.describe()
        self.assertEqual(info["name"], "gaussian")
        self.assertEqual(info["sigma"], 0.25)


if __name__ == "__main__":
    unittest.main()
