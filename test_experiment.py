import unittest

import numpy as np
from experiment import decisions, pvalue, simulate


class ExperimentTests(unittest.TestCase):
    def test_repeated_looks_adjust_threshold(self):
        result = decisions([0.03, 0.008, 0.2], [100, 200, 300])
        self.assertEqual(result["fixed"], (False, 300))
        self.assertEqual(result["sequential_unadjusted"], (True, 100))
        self.assertEqual(result["sequential_bonferroni"], (True, 200))

    def test_pvalues_are_symmetric_under_exchange(self):
        a = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
        b = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
        for binary in (True, False):
            self.assertAlmostEqual(pvalue(a, b, binary), pvalue(b, a, binary))

    def test_small_replay_is_reproducible(self):
        first = simulate(10, 42)
        self.assertEqual(first, simulate(10, 42))
        self.assertEqual(len(first["scenarios"]), 8)
