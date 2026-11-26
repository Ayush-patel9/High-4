import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m5_experiment_protocol import choose_trial


def scores(*pairs):
    return [{"absolute_error": e, "actual_units": n, "wape": e/n} for e, n in pairs]


class SelectionTest(unittest.TestCase):
    def test_pool_by_units_not_mean_of_fold_percentages(self):
        trials = {("reference", 220): scores((50, 100), (5000, 10000)),
                  ("candidate", 440): scores((50.2, 100), (4900, 10000))}
        self.assertEqual(choose_trial(trials), ("candidate", 440))

    def test_reject_single_fold_regression_despite_pooled_gain(self):
        trials = {("reference", 220): scores((50, 100), (5000, 10000)),
                  ("candidate", 440): scores((51, 100), (4000, 10000))}
        self.assertEqual(choose_trial(trials), ("reference", 220))

    def test_tie_keeps_reference(self):
        self.assertEqual(choose_trial({("reference", 220): scores((50, 100)),
                                       ("candidate", 220): scores((50, 100))}), ("reference", 220))

    def test_incomparable_or_invalid_scores_fail_closed(self):
        for bad in ([], scores((50, 101)), [{"absolute_error": float("nan"), "actual_units": 100, "wape": .5}]):
            with self.assertRaises(ValueError):
                choose_trial({("reference", 220): scores((50, 100)), ("bad", 220): bad})


if __name__ == "__main__":
    unittest.main()
