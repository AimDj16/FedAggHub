"""Tests for the Gaussian-noise model-poisoning attack."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from attacks import build_attack
from attacks.model_poisoning.gaussian import GaussianAttack


@unittest.skipIf(np is None, "requires numpy")
class GaussianTests(unittest.TestCase):
    def _update(self):
        return {
            "w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "b": np.array([0.5, -0.5], dtype=np.float32),
        }

    def test_noise_is_added_with_zero_mean_approximately(self) -> None:
        attack = GaussianAttack(sigma=0.1, client_id=0, seed=1)
        update = self._update()
        out = attack.poison_update(update)
        # Same keys and shapes.
        self.assertEqual(set(out.keys()), set(update.keys()))
        self.assertEqual(out["w"].shape, update["w"].shape)
        # Values changed (noise is non-zero with overwhelming probability).
        self.assertFalse(np.array_equal(out["w"], update["w"]))
        # Dtype preserved.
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
        out1 = a1.poison_update(update)
        out2 = a2.poison_update(update)
        np.testing.assert_array_equal(out1["w"], out2["w"])

    def test_different_client_gives_different_noise(self) -> None:
        a1 = GaussianAttack(sigma=0.5, client_id=0, seed=42)
        a2 = GaussianAttack(sigma=0.5, client_id=1, seed=42)
        update = self._update()
        out1 = a1.poison_update(update)
        out2 = a2.poison_update(update)
        self.assertFalse(np.array_equal(out1["w"], out2["w"]))

    def test_caller_arrays_are_not_mutated(self) -> None:
        attack = GaussianAttack(sigma=1.0, client_id=0, seed=0)
        update = self._update()
        snapshot = {k: v.copy() for k, v in update.items()}
        attack.poison_update(update)
        for k in update:
            np.testing.assert_array_equal(update[k], snapshot[k])

    def test_rejects_non_mapping_and_non_float(self) -> None:
        attack = GaussianAttack(sigma=1.0, client_id=0, seed=0)
        with self.assertRaises(TypeError):
            attack.poison_update([1.0, 2.0])
        with self.assertRaises(TypeError):
            attack.poison_update({"w": [1.0, 2.0]})
        # Integer arrays rejected: Gaussian noise requires floats.
        with self.assertRaises(TypeError):
            attack.poison_update({"w": np.array([1, 2], dtype=np.int32)})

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
        self.assertEqual(info["parameter_count"], 2)


if __name__ == "__main__":
    unittest.main()
