"""Tests for the BadNets-style tabular backdoor attack."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    # Skip before importing the optional package. Surface broken installations.
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("requires the numpy extra") from exc

from attacks import build_attack
from attacks.data_poisoning.backdoor import BackdoorAttack


class BackdoorTests(unittest.TestCase):
    def test_trigger_and_label_flip_only_selected_rows(self) -> None:
        attack = build_attack(
            "backdoor",
            source_class_index=1,
            target_class_index=0,
            trigger_indices=(0, 2),
            trigger_values=(-1.0, 2.0),
            poison_fraction=1.0,
            client_id=3,
            seed=17,
            dataset_id="toy",
        )
        features = np.zeros((5, 4), dtype=np.float32)
        labels = np.array([1, 0, 1, 2, 1], dtype=np.int64)

        out_f, out_y = attack.poison_data(features, labels, np.arange(5))

        # All three source-class rows now carry the trigger and label 0.
        for row in (0, 2, 4):
            self.assertEqual(out_y[row], 0)
            self.assertEqual(out_f[row, 0], -1.0)
            self.assertEqual(out_f[row, 2], 2.0)
        # Rows 1 and 3 untouched.
        np.testing.assert_array_equal(out_f[1], features[1])
        np.testing.assert_array_equal(out_f[3], features[3])
        self.assertEqual(out_y[1], 0)
        self.assertEqual(out_y[3], 2)
        # Caller's originals untouched.
        np.testing.assert_array_equal(features, np.zeros((5, 4), dtype=np.float32))
        # Plan recorded.
        self.assertEqual(attack.last_plan.selected_samples, 3)

    def test_respects_poison_fraction(self) -> None:
        attack = BackdoorAttack(
            source_class_index=1,
            target_class_index=0,
            trigger_indices=(0,),
            trigger_values=(-1.0,),
            poison_fraction=0.5,
            client_id=0,
            seed=1,
        )
        labels = np.array([1, 1, 1, 1, 0], dtype=np.int64)
        _, out_y = attack.poison_data(np.zeros((5, 2)), labels, np.arange(5))
        # 4 eligible, 50% => 2 flipped to 0 (plus the original 0).
        self.assertEqual(int((out_y == 0).sum()), 3)
        self.assertEqual(attack.last_plan.selected_samples, 2)

    def test_deterministic_selection(self) -> None:
        labels = np.array([1] * 20 + [0] * 20, dtype=np.int64)
        kwargs = dict(
            source_class_index=1,
            target_class_index=0,
            trigger_indices=(0,),
            trigger_values=(-1.0,),
            poison_fraction=0.25,
            client_id=7,
            seed=42,
        )
        a1 = BackdoorAttack(**kwargs)
        a2 = BackdoorAttack(**kwargs)
        a1.poison_data(np.zeros((40, 2)), labels, np.arange(40))
        a2.poison_data(np.zeros((40, 2)), labels, np.arange(40))
        np.testing.assert_array_equal(
            a1.last_plan.poisoned_positions, a2.last_plan.poisoned_positions
        )

    def test_no_eligible_samples_is_noop(self) -> None:
        attack = BackdoorAttack(
            source_class_index=1,
            target_class_index=0,
            trigger_indices=(0,),
            trigger_values=(-1.0,),
            poison_fraction=1.0,
            client_id=0,
            seed=0,
        )
        features = np.zeros((3, 2), dtype=np.float32)
        labels = np.array([0, 0, 0], dtype=np.int64)
        out_f, out_y = attack.poison_data(features, labels, np.arange(3))
        np.testing.assert_array_equal(out_f, features)
        np.testing.assert_array_equal(out_y, labels)
        self.assertEqual(attack.last_plan.selected_samples, 0)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BackdoorAttack(
                source_class_index=1, target_class_index=1,
                trigger_indices=(0,), trigger_values=(1.0,),
                poison_fraction=0.5, client_id=0,
            )
        with self.assertRaises(ValueError):
            BackdoorAttack(
                source_class_index=1, target_class_index=0,
                trigger_indices=(0, 0), trigger_values=(1.0, 2.0),
                poison_fraction=0.5, client_id=0,
            )
        with self.assertRaises(ValueError):
            BackdoorAttack(
                source_class_index=1, target_class_index=0,
                trigger_indices=(0,), trigger_values=(1.0, 2.0),
                poison_fraction=0.5, client_id=0,
            )
        with self.assertRaises(ValueError):
            BackdoorAttack(
                source_class_index=1, target_class_index=0,
                trigger_indices=(-1,), trigger_values=(1.0,),
                poison_fraction=0.5, client_id=0,
            )
        with self.assertRaises(KeyError):
            build_attack("does_not_exist")

    def test_trigger_index_out_of_bounds_at_call(self) -> None:
        attack = BackdoorAttack(
            source_class_index=1, target_class_index=0,
            trigger_indices=(5,), trigger_values=(1.0,),
            poison_fraction=1.0, client_id=0,
        )
        with self.assertRaises(ValueError):
            attack.poison_data(
                np.zeros((3, 2)),
                np.array([1, 1, 0], dtype=np.int64),
                np.arange(3),
            )


if __name__ == "__main__":
    unittest.main()
