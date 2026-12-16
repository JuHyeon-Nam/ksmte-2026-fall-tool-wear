"""Regression tests requiring only Python's standard library."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_history_demo import EXAMPLES, stage
from temporal import StageHistory


class HistoryTests(unittest.TestCase):
    def test_reset_starts_a_new_run(self):
        history = StageHistory()
        history.update([0.98, 0.01, 0.01])
        history.reset()
        self.assertEqual(stage(history.update([0.01, 0.01, 0.98])), 2)

    def test_equal_log_weights_give_geometric_mean(self):
        history = StageHistory(retention=0.5)
        first = [0.6, 0.3, 0.1]
        second = [0.1, 0.3, 0.6]
        history.update(first)
        combined = history.update(second)
        mass = [math.sqrt(a * b) for a, b in zip(first, second)]
        for p, wanted in zip(combined, mass):
            self.assertAlmostEqual(p, wanted / sum(mass))

    def test_transient_and_sustained_changes(self):
        history = StageHistory()
        self.assertEqual([stage(p) for p in EXAMPLES], [1, 1, 2, 1, 2, 2, 2])
        self.assertEqual([stage(history.update(p)) for p in EXAMPLES], [1, 1, 1, 1, 1, 2, 2])

    def test_older_inputs_still_contribute(self):
        history = StageHistory()
        history.update([0.98, 0.01, 0.01])
        history.update([0.25, 0.25, 0.5])
        p = history.update([0.25, 0.25, 0.5])
        self.assertGreater(p[0], p[2])
        self.assertAlmostEqual(sum(p), 1.0)

    def test_zero_and_invalid_probabilities(self):
        history = StageHistory()
        self.assertAlmostEqual(history.update([0, 0, 1])[2], 1.0)
        for p in ([-1, 1, 1], [1, 1, 1], [0, 1], [math.nan, 0, 1], [0, math.inf, 1]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                history.update(p)

    def test_invalid_retention(self):
        for value in (-0.01, 1.0, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                StageHistory(value)


if __name__ == "__main__":
    unittest.main()
