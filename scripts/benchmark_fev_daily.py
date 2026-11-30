"""Benchmark all course model families on M5 and Favorita with one shared protocol."""

import argparse
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from benchmark_retail_models import MODEL_NAMES, SEED, TRAIN_CAP, UNDERAGE_COST, OVERAGE_COST, fit_predict
from build_fev_daily_features import CALENDAR as CALENDAR_FEATURES
from train_m5_models import point_metrics, stocking_metrics


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fev_daily_development_v2"
DEFAULT_OUTPUT = ROOT / "models" / "m5_accuracy_improvement" / "comparison_multi_dataset_v1"
TARGET_FEATURES = [
    "sales_lag_14d", "sales_lag_21d", "sales_lag_28d", "sales_lag_42d", "sales_lag_56d",
    "sales_lag_364d", "sales_mean_7d", "sales_mean_28d", "sales_mean_56d", "sales_std_28d",
    "sales_nonzero_rate_28d", "sales_observed_days_28d",
]


def training_groups(train, series_ids):
    stats = train.groupby("series_id", sort=False).units_sold.agg(
        mean_volume="mean", zero_fraction=lambda values: (values == 0).mean())
    stats = stats.reindex(series_ids).dropna()
    stats["volume_tier"] = pd.qcut(stats.mean_volume.rank(method="first"), 3,
                                   labels=["low", "medium", "high"]).astype(str)
    stats["zero_frequency"] = pd.cut(stats.zero_fraction, [-0.001, 0.25, 0.5, 0.75, 1.001],
                                     labels=["<25%", "25–50%", "50–75%", "75%+"]).astype(str)
    return stats[["volume_tier", "zero_frequency"]]


def segments(valid, predictions, groups):
    frame = valid[["series_id", "store_id", "date", "units_sold"]].copy()
    frame["date_label"] = frame.date.dt.strftime("%Y-%m-%d")
    frame["month"] = frame.date.dt.strftime("%Y-%m")
    frame = frame.join(groups, on="series_id")
    output = {}
    for model, forecast in predictions.items():
        frame["absolute_error"] = np.abs(frame.units_sold.to_numpy() - forecast)
        dimensions = ("store_id", "volume_tier", "zero_frequency", "date_label", "month")
        rows_by_dim = {}
        for dim in dimensions:
            values = []
            for label, part in frame.groupby(dim, observed=True, sort=True):
                actual = float(part.units_sold.sum())
                error = float(part.absolute_error.sum())
                values.append({"group": str(label), "rows": len(part), "actual_units": actual,
                               "absolute_error": error, "wape": error / actual if actual else None})
            rows_by_dim["store" if dim == "store_id" else "date" if dim == "date_label" else dim] = values
        output[model] = rows_by_dim
    return output


def load_partition(db, features_path, spec):
    db.read_parquet(str(features_path)).create_view("bench_features")
    columns = spec["feature_names"]
    projection = ", ".join(["series_id", "store_id", "date", "units_sold", *columns])
    all_rows = db.sql(f"SELECT {projection} FROM bench_features ORDER BY series_id, date").df()
    db.execute("DROP VIEW bench_features")
    target_valid = all_rows.units_sold.notna() & np.isfinite(all_rows.units_sold) & (all_rows.units_sold >= 0)
    train = all_rows[(all_rows.date <= pd.Timestamp(spec["training_cutoff"])) & target_valid].copy()
    valid = all_rows[(all_rows.date >= pd.Timestamp(spec["validation_start"]))
                     & (all_rows.date <= pd.Timestamp(spec["validation_end"])) & target_valid].copy()
    if train.empty or valid.empty:
        raise ValueError(f"Missing labeled train or validation rows for {spec['name']}")
    return train, valid, columns


def run_dataset(db, data_root, spec, output, train_cap):
    train, valid, columns = load_partition(db, data_root / spec["features_file"], spec)
    rng = np.random.default_rng(SEED)
    sample_idx = np.sort(rng.choice(len(train), min(len(train), train_cap), replace=False))
    sampled = train.iloc[sample_idx]
    y_train = sampled.units_sold.to_numpy(dtype=np.float32)
    y_valid = valid.units_sold.to_numpy(dtype=np.float64)
    groups = training_groups(train, valid.series_id.unique())
    featuresets = {"full": columns}
    reduced = [column for column in columns if column not in CALENDAR_FEATURES]
    if len(reduced) < len(columns):
        featuresets["without_calendar"] = reduced

    result, ablation, forecasts = {}, {}, {}
    best_name, best_wape, best_artifact = None, float("inf"), None
    for feature_set, selected in featuresets.items():
        x_train = sampled[selected].to_numpy(dtype=np.float32, na_value=np.nan)
        x_valid = valid[selected].to_numpy(dtype=np.float32, na_value=np.nan)
        np.nan_to_num(x_train, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        np.nan_to_num(x_valid, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        for name in MODEL_NAMES:
            key = name
            artifact_tmp = output / f".{spec['name']}_{name}.tmp"
            save = artifact_tmp if feature_set == "full" else None
            print(f"{spec['name']}: fit {key} [{feature_set}] on {len(sampled):,} rows", flush=True)
            prediction, _, efficiency = fit_predict(name, x_train, y_train, x_valid, selected, save_path=save)
            metrics = point_metrics(y_valid, prediction, allow_fractional=True)
            policy = stocking_metrics(y_valid, prediction, UNDERAGE_COST, OVERAGE_COST, allow_fractional=True)
            row = {"name": name, "family": name, "feature_set": feature_set, **metrics,
                   "signed_bias_ratio": float((prediction.sum() - y_valid.sum()) / y_valid.sum()),
                   "provisional_nsc": policy["nsc"], **efficiency}
            print(f"  WAPE {metrics['wape']:.4%}; fit {efficiency['training_seconds']:.1f}s", flush=True)
            if feature_set == "full":
                result[name] = row
                forecasts[name] = prediction
                if metrics["wape"] < best_wape:
                    if best_artifact and best_artifact.exists():
                        best_artifact.unlink()
                    best_name, best_wape = name, metrics["wape"]
                    best_artifact = output / f"{spec['name']}_best_{name}.model"
                    artifact_tmp.replace(best_artifact)
                else:
                    artifact_tmp.unlink(missing_ok=True)
            else:
                ablation[name] = row

    prediction_frame = valid[["series_id", "store_id", "date", "units_sold"]].copy()
    for name, prediction in forecasts.items():
        prediction_frame[f"pred_{name}"] = prediction
    prediction_file = output / f"{spec['name']}_validation_predictions.parquet"
    db.from_df(prediction_frame).write_parquet(str(prediction_file), compression="zstd")
    return {
        "config": spec["config"], "training_cutoff": spec["training_cutoff"],
        "validation_start": spec["validation_start"], "validation_end": spec["validation_end"],
        "validation_rows": len(valid), "training_rows_available": len(train),
        "training_rows_used": len(sampled), "holdout_start": spec["reserved_holdout_start"],
        "holdout_materialized": False, "holdout_accessed": False,
        "target_feature_names": TARGET_FEATURES, "calendar_feature_names": sorted(CALENDAR_FEATURES),
        "dynamic_covariates_used": [], "models": result,
        "feature_ablation": {
            "analysis": "Same 17 predictors versus removing shared calendar fields for each estimator.",
            "results": ablation,
        },
        "error_analysis": segments(valid, forecasts, groups),
        "efficiency": {name: {field: row[field] for field in
                              ("training_seconds", "inference_seconds", "model_bytes")}
                       for name, row in result.items()},
        "best_sample_model": best_name, "best_model_artifact": best_artifact.name,
        "validation_predictions": prediction_file.name,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-cap", type=int, default=TRAIN_CAP)
    args = parser.parse_args()
    data_root, output = args.data_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        datasets = {name: run_dataset(db, data_root, spec, output, args.train_cap)
                    for name, spec in manifest["datasets"].items()}
    report = {
        "purpose": "Course comparison comparison across two recommended FEV daily retail datasets",
        "protocol": manifest["protocol"], "forecast_lead_days": manifest["forecast_lead_days"],
        "validation_days": manifest["validation_days"], "training_sample_seed": SEED,
        "training_rows_cap": args.train_cap,
        "sampling": "Each estimator in each dataset uses the same deterministic sample of eligible training rows.",
        "shared_feature_pipeline": manifest["feature_protocol"],
        "features": manifest["datasets"]["m5"]["feature_names"],
        "holdout_accessed": False,
        "stocking_cost_assumption": {"underage_cost": UNDERAGE_COST, "overage_cost": OVERAGE_COST,
                                     "status": "Documented project assumption: shortage 2, excess 1"},
        "datasets": datasets,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved shared-protocol report: {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
