"""Tests for scaling / model-replacement and sign-flipping attacks."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    # Skip before importing the optional package. Surface broken installations.
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("requires the numpy extra") from exc

from attacks import build_attack
from attacks.model_poisoning.scaling import ScalingAttack, SignFlippingAttack


class ScalingTests(unittest.TestCase):
    def _update(self):
        return {
            "w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "b": np.array([0.5, -0.5], dtype=np.float32),
        }

    def test_scaling_multiplies_every_coordinate(self) -> None:
        attack = build_attack(
            "scaling", factor=10.0, client_id=0, seed=0, dataset_id="toy"
        )
        update = self._update()
        out = attack.poison_update(update)

        np.testing.assert_allclose(out["w"], update["w"] * 10.0)
        np.testing.assert_allclose(out["b"], update["b"] * 10.0)
        # Caller's arrays untouched.
        np.testing.assert_array_equal(update["w"], [[1.0, 2.0], [3.0, 4.0]])
        # Dtypes preserved.
        self.assertEqual(out["w"].dtype, np.float32)
        self.assertEqual(out["b"].dtype, np.float32)
        self.assertEqual(attack.last_plan.factor, 10.0)
        self.assertEqual(attack.last_plan.step, "scale")

    def test_model_replacement_factor(self) -> None:
        # Classic FedAvg replacement factor: N / |S_t| = 50 / 5 = 10.
        attack = ScalingAttack(factor=50 / 5, client_id=0)
        update = self._update()
        out = attack.poison_update(update)
        np.testing.assert_allclose(out["w"], update["w"] * 10.0)

    def test_sign_flipping_negates_update(self) -> None:
        attack = build_attack("sign_flipping", client_id=0, seed=0)
        update = self._update()
        out = attack.poison_update(update)

        np.testing.assert_allclose(out["w"], -update["w"])
        np.testing.assert_allclose(out["b"], -update["b"])
        self.assertEqual(attack.last_plan.factor, -1.0)
        self.assertEqual(attack.last_plan.step, "sign_flip")

    def test_zero_factor_is_allowed(self) -> None:
        attack = ScalingAttack(factor=0.0, client_id=0)
        update = self._update()
        out = attack.poison_update(update)
        np.testing.assert_array_equal(out["w"], np.zeros_like(update["w"]))

    def test_rejects_non_mapping_input(self) -> None:
        attack = ScalingAttack(factor=2.0, client_id=0)
        with self.assertRaises(TypeError):
            attack.poison_update([1.0, 2.0, 3.0])
        with self.assertRaises(TypeError):
            attack.poison_update({"w": [1.0, 2.0]})  # list, not ndarray

    def test_rejects_non_finite_factor(self) -> None:
        with self.assertRaises(ValueError):
            ScalingAttack(factor=float("nan"), client_id=0)
        with self.assertRaises(ValueError):
            ScalingAttack(factor=float("inf"), client_id=0)

    def test_describe_records_parameters(self) -> None:
        attack = ScalingAttack(factor=3.0, client_id=1, seed=2, dataset_id="ton_iot")
        attack.poison_update(self._update())
        info = attack.describe()
        self.assertEqual(info["name"], "scaling")
        self.assertEqual(info["factor"], 3.0)
        self.assertEqual(info["parameter_count"], 2)
        self.assertIn("parameters_sha256", info)


if __name__ == "__main__":
    unittest.main()
