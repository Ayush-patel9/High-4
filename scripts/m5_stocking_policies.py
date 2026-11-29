"""Fixed development-only inventory policy search for nonnegative forecasts."""

import numpy as np

from m5_metrics import stock_quantity, stocking_metrics


POINT_SCALES = (0.75, 1.0, 1.1, 1.2, 1.3, 1.5)
POINT_OFFSETS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def integer_policy_candidates(point, quantile=None, margin=0.0):
    result = {f"point_{rounding}": stock_quantity(point, rounding=rounding)
              for rounding in ("floor", "nearest", "ceiling")}
    for scale in POINT_SCALES:
        for offset in POINT_OFFSETS:
            result[f"floor_scale_{scale:g}_offset_{offset:g}"] = stock_quantity(
                np.asarray(point, dtype=float) * scale, offset, rounding="floor")
    result["safety_margin"] = stock_quantity(point, margin)
    if quantile is not None:
        for rounding in ("floor", "nearest", "ceiling"):
            result[f"quantile_{rounding}"] = stock_quantity(quantile, rounding=rounding)
    return result


def select_integer_policy(actual, quantities, underage_cost=2.0, overage_cost=1.0):
    scores = {name: stocking_metrics(actual, quantity, underage_cost, overage_cost)
              for name, quantity in quantities.items()}
    if not scores or any(score["actual_units"] <= 0 for score in scores.values()):
        raise ValueError("Policy calibration requires positive observed units and candidates")
    selected = min(scores, key=lambda name: (scores[name]["cost"], name))
    return selected, scores
