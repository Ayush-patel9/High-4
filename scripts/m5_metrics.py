"""Forecast and newsvendor stocking metrics shared across M5 experiments."""

import math

import numpy as np


DEFAULT_UNDERAGE_COST = 2.0
DEFAULT_OVERAGE_COST = 1.0


def paired_values(actual, forecast, *, allow_fractional=False):
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    if actual.ndim != 1 or forecast.shape != actual.shape or not actual.size:
        raise ValueError("Expected nonempty, aligned one-dimensional arrays")
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("Metrics require finite values")
    if (actual < 0).any() or (forecast < 0).any() or (not allow_fractional and (actual != np.floor(actual)).any()):
        raise ValueError("Sales must be nonnegative whole units and predictions nonnegative")
    return actual, forecast


def point_metrics(actual, predicted, *, allow_fractional=False):
    actual, predicted = paired_values(actual, predicted, allow_fractional=allow_fractional)
    actual_units = float(actual.sum()) if allow_fractional else int(actual.sum())
    error = float(np.abs(actual - predicted).sum())
    return {"absolute_error": error, "actual_units": actual_units,
            "wape": error / actual_units if actual_units else None}


def stocking_metrics(actual, quantity, underage_cost=DEFAULT_UNDERAGE_COST,
                     overage_cost=DEFAULT_OVERAGE_COST, *, allow_fractional=False):
    actual, quantity = paired_values(actual, quantity, allow_fractional=allow_fractional)
    costs = (underage_cost, overage_cost)
    if not all(math.isfinite(cost) and cost > 0 for cost in costs):
        raise ValueError("Unit costs must be positive finite numbers")
    shortage = float(np.maximum(actual - quantity, 0).sum())
    excess = float(np.maximum(quantity - actual, 0).sum())
    actual_units = float(actual.sum()) if allow_fractional else int(actual.sum())
    cost = underage_cost * shortage + overage_cost * excess
    if not math.isfinite(cost):
        raise ValueError("Stocking cost overflowed")
    return {"understock_units": shortage, "overstock_units": excess,
            "stocked_units": float(quantity.sum()), "actual_units": actual_units,
            "cost": cost, "nsc": cost / actual_units if actual_units else None}


def stock_quantity(forecast, margin=0.0, rounding='ceiling'):
    """Whole-unit quantity under an explicitly selected rounding convention."""
    values = np.asarray(forecast, dtype=np.float64)
    if not np.isfinite(values).all() or not math.isfinite(margin) or margin < 0:
        raise ValueError("Forecasts must be finite and the margin finite and nonnegative")
    values = np.maximum(values + margin, 0)
    if rounding == "ceiling":
        return np.ceil(values)
    if rounding == "floor":
        return np.floor(values)
    if rounding == "nearest":
        return np.floor(values + 0.5)
    raise ValueError("Rounding must be ceiling, floor or nearest")
