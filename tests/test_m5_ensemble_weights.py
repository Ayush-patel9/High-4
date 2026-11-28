import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m5_ensemble_weights import (
    _l1_weights_lp, choose_method, fit_blend, l1_weights, leave_one_fold_out, volume_tier,
)


def synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.gamma(1.0, 2.0, (n, 4))
    y = rng.poisson(0.6 * p[:, 0] + 0.3 * p[:, 2]).astype(float)
    return p, y


class WeightTest(unittest.TestCase):
    def test_irls_matches_exact_lp(self):
        p, y = synthetic(2000)
        for convex in (False, True):
            irls = l1_weights(p, y, convex=convex, exact_rows=0)
            exact = _l1_weights_lp(p, y, convex=convex)
            self.assertLessEqual(np.abs(y - p @ irls).sum(), np.abs(y - p @ exact).sum() * 1.0005)

    def test_constraints(self):
        p, y = synthetic(5000)
        convex = l1_weights(p, y, convex=True)
        free = l1_weights(p, y, convex=False)
        self.assertAlmostEqual(convex.sum(), 1.0, places=6)
        self.assertTrue((convex >= 0).all() and (free >= 0).all())
        # Free weights can only do at least as well as convex ones.
        self.assertLessEqual(np.abs(y - p @ free).sum(), np.abs(y - p @ convex).sum() + 1e-6)

    def test_rejects_nonfinite(self):
        p, y = synthetic(100)
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            l1_weights(p, y, convex=False)

    def test_tiers_put_missing_history_in_lowest(self):
        self.assertEqual(volume_tier([np.nan, 0.0, 0.5, 3.0, 100.0]).tolist(), [0, 0, 1, 2, 3])


class ProtocolTest(unittest.TestCase):
    def folds(self):
        out = []
        for seed in range(3):
            p, y = synthetic(4000, seed)
            out.append({"predictions": p, "actual": y, "trailing_mean": p[:, 0]})
        return out

    def test_out_of_fold_weights_never_see_held_fold(self):
        folds = self.folds()
        before = leave_one_fold_out(["a", "b", "c", "d"], folds, "a", methods=("reference", "free_l1"))
        folds[0]["actual"] = folds[0]["actual"] * 0 + 1e6  # corrupt only the held labels of fold 0
        after = leave_one_fold_out(["a", "b", "c", "d"], folds, "a", methods=("reference", "free_l1"))
        # Fold 0 is scored with weights fitted on folds 1-2, so its error moves
        # only through its own labels; folds 1-2 change because fold 0 trains them.
        held = fit_blend("free_l1", list("abcd"), np.concatenate([f["predictions"] for f in folds[1:]]),
                         np.concatenate([f["actual"] for f in folds[1:]]), None, "a")
        expected = np.abs(folds[0]["actual"] - held.predict(folds[0]["predictions"], None)).sum()
        self.assertAlmostEqual(after["free_l1"][0]["absolute_error"], expected, delta=expected * 1e-9)
        self.assertNotEqual(before["free_l1"][1]["absolute_error"], after["free_l1"][1]["absolute_error"])

    def test_holiday_rows_use_reference(self):
        p, y = synthetic(6000)
        holiday = np.zeros(len(y), bool)
        holiday[:500] = True
        blend = fit_blend("tiered_holiday_ref", list("abcd"), p, y, p[:, 0], "a", holiday)
        forecast = blend.predict(p, p[:, 0], holiday)
        np.testing.assert_array_equal(forecast[:500], p[:500, 0])
        plain = fit_blend("tiered_l1", list("abcd"), p[500:], y[500:], p[500:, 0], "a")
        np.testing.assert_allclose(forecast[500:], plain.predict(p[500:], p[500:, 0]))

    def test_gate_requires_minimum_gain_and_no_fold_regression(self):
        def s(*errors):
            return [{"absolute_error": e, "actual_units": 1000.0, "wape": e / 1000} for e in errors]
        self.assertEqual(choose_method({"reference": s(600, 600), "free_l1": s(599, 599)}), "reference")
        self.assertEqual(choose_method({"reference": s(600, 600), "free_l1": s(590, 590)}), "free_l1")
        self.assertEqual(choose_method({"reference": s(600, 600), "free_l1": s(604, 560)}), "reference")


if __name__ == "__main__":
    unittest.main()
