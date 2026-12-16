import unittest

import numpy as np

from analyse import flags
from pilot import allocate


class PilotTests(unittest.TestCase):
    def test_balanced_reproducible(self):
        y = np.arange(147701) % 10
        groups = np.arange(len(y))
        groups[:4000] //= 4
        for skew in (False, True):
            ids, report = allocate(y, groups, 42, skew)
            np.testing.assert_array_equal(ids, allocate(y, groups, 42, skew)[0])
            self.assertLessEqual(np.ptp(np.bincount(ids)), 1)
            self.assertEqual(np.ptp(ids[:4000].reshape(-1, 4), axis=1).max(), 0)
            self.assertEqual(report["mean_tv"] > .1, skew)

    def test_reject_oversized_group(self):
        with self.assertRaises(ValueError):
            allocate(np.arange(300)%10, np.zeros(300, int), 42, False)

    def test_equal_scores(self):
        np.testing.assert_allclose(flags(np.ones(30)), .1)
        self.assertAlmostEqual(flags(np.arange(30)).sum(), 3)


if __name__ == "__main__":
    unittest.main()
