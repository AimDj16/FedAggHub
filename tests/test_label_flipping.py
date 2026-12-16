"""Tests for label-flipping attacks.

Uses ``unittest`` to match the rest of FedAggHub. NumPy is optional in the
core package, so the suite is skipped when it is unavailable.
"""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    # Skip before importing the optional package. Surface broken installations.
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("requires the numpy extra") from exc

from attacks import build_attack
from attacks.data_poisoning.label_flipping import LabelFlippingAttack


class LabelFlippingTests(unittest.TestCase):
    def test_targeted_flips_only_source_class(self) -> None:
        attack = build_attack(
            "label_flipping_targeted",
            source_class_index=1,
            target_class_index=0,
            poison_fraction=1.0,
            client_id=3,
            seed=17,
            num_classes=10,
        )
        features = np.zeros((5, 4), dtype=np.float32)
        labels = np.array([1, 0, 1, 2, 1], dtype=np.int64)
        _, out = attack.poison_data(features, labels, sample_ids=np.arange(5))

        # All three class-1 samples flipped to 0; others untouched.
        self.assertEqual(out.tolist(), [0, 0, 0, 2, 0])
        # plan records three selected positions.
        self.assertEqual(attack.last_plan.selected_samples, 3)

    def test_respects_poison_fraction(self) -> None:
        attack = LabelFlippingAttack(
            source_class_index=1,
            target_class_index=0,
            poison_fraction=0.5,
            client_id=0,
            seed=17,
            num_classes=10,
        )
        labels = np.array([1, 1, 1, 1, 0], dtype=np.int64)
        _, out = attack.poison_data(np.zeros((5, 4)), labels, np.arange(5))
        # 4 eligible, 50% => 2 flipped.
        self.assertEqual(int((out == 0).sum()), 3)  # 2 flipped + 1 original 0
        self.assertEqual(attack.last_plan.selected_samples, 2)

    def test_deterministic_selection(self) -> None:
        labels = np.array([1] * 10 + [0] * 10, dtype=np.int64)
        a1 = LabelFlippingAttack(
            source_class_index=1, target_class_index=0,
            poison_fraction=0.3, client_id=5, seed=42, num_classes=2,
        )
        a2 = LabelFlippingAttack(
            source_class_index=1, target_class_index=0,
            poison_fraction=0.3, client_id=5, seed=42, num_classes=2,
        )
        a1.poison_data(np.zeros((20, 4)), labels, np.arange(20))
        a2.poison_data(np.zeros((20, 4)), labels, np.arange(20))
        np.testing.assert_array_equal(
            a1.last_plan.poisoned_positions, a2.last_plan.poisoned_positions
        )

    def test_no_eligible_samples_is_noop(self) -> None:
        attack = LabelFlippingAttack(
            source_class_index=1, target_class_index=0,
            poison_fraction=1.0, client_id=0, seed=0, num_classes=2,
        )
        labels = np.array([0, 0, 0], dtype=np.int64)
        _, out = attack.poison_data(np.zeros((3, 4)), labels, np.arange(3))
        np.testing.assert_array_equal(out, labels)
        self.assertEqual(attack.last_plan.selected_samples, 0)

    def test_untargeted_shifts_labels(self) -> None:
        attack = build_attack(
            "label_flipping_untargeted",
            source_class_index=1,
            target_class_index=0,
            poison_fraction=1.0,
            client_id=0,
            seed=0,
            num_classes=5,
        )
        labels = np.array([1, 2, 3], dtype=np.int64)
        _, out = attack.poison_data(np.zeros((3, 4)), labels, np.arange(3))
        # Only class-1 samples are eligible; they shift 1 -> 2.
        self.assertEqual(out.tolist(), [2, 2, 3])

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LabelFlippingAttack(
                source_class_index=1, target_class_index=1,
                poison_fraction=0.5, client_id=0, seed=0, num_classes=2,
            )
        with self.assertRaises(ValueError):
            LabelFlippingAttack(
                source_class_index=1, target_class_index=0,
                poison_fraction=1.5, client_id=0, seed=0, num_classes=2,
            )
        with self.assertRaises(KeyError):
            build_attack("does_not_exist")


if __name__ == "__main__":
    unittest.main()
