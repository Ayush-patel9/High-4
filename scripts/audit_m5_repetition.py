"""Measure repetition and error concentration on the saved M5 validation features."""

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from audit_m5_accuracy import END, START, demand_buckets, independent_metrics
from train_m5_models import FROZEN_FEATURES, PROJECT, load_saved_model, matches_feature_digest, predict


def rate(mask, denominator):
    return int(mask.sum()) / denominator if denominator else None


def audit(features):
    reference_dir = PROJECT / "models/m5_phase7"
    reference = json.loads((reference_dir / "validation_report.json").read_text(encoding="utf-8"))
    feature_bytes = FROZEN_FEATURES.read_bytes()
    if not matches_feature_digest(feature_bytes, reference["frozen_predictors_sha256"]):
        raise ValueError("Frozen feature list differs from the saved reference report.")
    frozen = json.loads(feature_bytes)
    columns = frozen["selected_features"]
    model = load_saved_model(reference_dir / "point_model.txt")
    if model.feature_name() != columns:
        raise ValueError("Predictor order differs from the saved reference model.")
    with duckdb.connect() as db:
        source = db.read_parquet(str(features))
        bounds = source.aggregate("min(date), max(date), count(*)").fetchall()[0]
        if bounds != (START, END, reference["latest_development_validation"]["validation_rows"]):
            raise ValueError("Expected only the saved M5 development validation window.")
        selected = ["series_id", "date", "forecast_cutoff", "units_sold", *columns]
        frame = source.project(", ".join(selected)).order("series_id, date").df()
    if not (frame.date - frame.forecast_cutoff).dt.days.eq(frozen["forecast_lead_days"]).all():
        raise ValueError("Unexpected cutoff in validation features.")
    if frame.duplicated(["series_id", "date"]).any():
        raise ValueError("Duplicate series/date keys in validation features.")

    for name, levels in zip(frozen["selected_categorical_features"], model.pandas_categorical, strict=True):
        frame[name] = frame[name].astype(pd.CategoricalDtype(categories=levels))
    actual = frame.units_sold.to_numpy(dtype=np.float64)
    forecast = predict(model, frame, columns, reference["point_configuration"]["rounds"])
    lag = frame.sales_lag_14d.to_numpy(dtype=np.float64)
    rolling = frame.sales_mean_28d.to_numpy(dtype=np.float64)
    if not all(np.isfinite(value).all() and (value >= 0).all() for value in (actual, forecast, lag, rolling)):
        raise ValueError("This window should have valid labels, forecasts and baseline history throughout.")
    reference_scores = independent_metrics(actual, forecast)
    expected = reference["latest_development_validation"]["forecast_comparison"]["lightgbm"]
    if not math.isclose(reference_scores["absolute_error"], expected["absolute_error"], rel_tol=1e-9):
        raise ValueError("The validation forecast does not reproduce the saved reference result.")

    positive = actual > 0
    lag_positive = lag > 0
    exact = actual == lag
    n = len(actual)
    buckets = demand_buckets(actual, forecast)
    for bucket in buckets:
        bucket["row_share"] = bucket["rows"] / n
    return {
        "dataset": "M5 California FOODS_3",
        "split": "development validation",
        "validation_start": START.isoformat(),
        "validation_end": END.isoformat(),
        "forecast_lead_days": frozen["forecast_lead_days"],
        "rows": n,
        "actual_units": int(actual.sum()),
        "mean_sales": float(actual.mean()),
        "zero_sales_share": rate(~positive, n),
        "repetition": {
            "exact_repeat_share": rate(exact, n),
            "zero_share_of_exact_matches": rate(exact & ~positive, int(exact.sum())),
            "exact_repeat_on_positive_days": rate(exact & positive, int(positive.sum())),
            "positive_after_positive": rate(positive & lag_positive, int(lag_positive.sum())),
            "positive_after_zero": rate(positive & ~lag_positive, int((~lag_positive).sum())),
            "zero_positive_switch_share": rate(positive != lag_positive, n),
        },
        "reference": reference_scores,
        "repeat_wape": independent_metrics(actual, lag)["wape"],
        "moving_average_wape": independent_metrics(actual, rolling)["wape"],
        "actual_sales_buckets": buckets,
    }


def plot(data, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    fig.suptitle("Why repeating past sales falls short on M5", fontsize=15, weight="bold")
    repeat = data["repetition"]
    values = [repeat["positive_after_zero"], repeat["positive_after_positive"]]
    left.bar(["Zero sales", "Some sales"], values, color=["#a8b4a2", "#234e39"], width=.56)
    for index, value in enumerate(values):
        left.text(index, value + .025, f"{value:.1%}", ha="center")
    left.set(title="Chance of a sale on the target day", xlabel="Sales 14 days earlier", ylim=(0, 1))
    left.yaxis.set_major_formatter(PercentFormatter(1))

    buckets = data["actual_sales_buckets"]
    for label, key, shift, color in [
        ("Share of rows", "row_share", -.18, "#a8b4a2"),
        ("Share of absolute error", "share_of_error", .18, "#a65035"),
    ]:
        right.bar([i + shift for i in range(len(buckets))], [bucket[key] for bucket in buckets],
                  width=.34, color=color, label=label)
    right.set_xticks(range(len(buckets)), ["0", "1", "2-4", "5-9", "10+"])
    right.set(title="Where the reference misses", xlabel="Actual units sold on target day", ylim=(0, .68))
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e8e2")
        ax.set_axisbelow(True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=PROJECT / "data/features/validation.parquet")
    parser.add_argument("--output", type=Path, default=PROJECT / "reports/m5_repetition_audit.json")
    parser.add_argument("--plot", type=Path, help="Optional destination for the diagnostic plot.")
    args = parser.parse_args()
    data = audit(args.features)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        plot(data, args.plot)
    print(f"Audited {data['rows']:,} validation rows.")


if __name__ == "__main__":
    main()
