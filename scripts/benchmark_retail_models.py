"""Run the course-model benchmark and three systematic analyses on M5 development data.

The benchmark uses one deterministic, shared training-row sample for all estimators,
the frozen predictors, and the latest 14-day-cutoff development validation block.
It never opens or scores the reserved holdout.
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from train_m5_models import FEATURE_DIR, FROZEN_FEATURES, point_metrics, stocking_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "models" / "m5_accuracy_improvement" / "comparison_benchmark_v3"
HOLDOUT_START = pd.Timestamp("2016-01-09")
SEED = 42
THREADS = 6
TRAIN_CAP = 250_000
UNDERAGE_COST = 2.0
OVERAGE_COST = 1.0

CALENDAR_FEATURES = {
    "day_of_week", "month", "day_of_month", "day_of_year", "iso_week_of_year",
    "is_new_years_day", "is_thanksgiving", "is_christmas_day", "snap_CA",
}
MODEL_NAMES = (
    "pca_ridge", "decision_tree", "random_forest", "adaboost",
    "gradient_boosting", "hist_gradient_boosting", "xgboost", "lightgbm_l1",
)


def estimator(name):
    if name == "pca_ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PCA(n_components=0.95, svd_solver="full", random_state=SEED),
                             Ridge(alpha=10.0))
    if name == "decision_tree":
        return DecisionTreeRegressor(max_depth=18, min_samples_leaf=100,
                                     max_features=0.85, random_state=SEED)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=60, max_depth=18, min_samples_leaf=60,
                                     max_features=0.75, max_samples=0.8, n_jobs=THREADS,
                                     random_state=SEED)
    if name == "adaboost":
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4, min_samples_leaf=100,
                                                                 random_state=SEED),
                                 n_estimators=35, learning_rate=0.05, loss="linear",
                                 random_state=SEED)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(loss="huber", n_estimators=60, learning_rate=0.05,
                                         max_depth=3, min_samples_leaf=100, max_features=0.8,
                                         subsample=0.8, random_state=SEED)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(loss="absolute_error", max_iter=120,
                                             max_leaf_nodes=31, min_samples_leaf=100,
                                             l2_regularization=2.0, early_stopping=False,
                                             random_state=SEED)
    if name == "xgboost":
        return xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=180, max_depth=7,
                                learning_rate=0.05, min_child_weight=100, subsample=0.8,
                                colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
                                n_jobs=THREADS, random_state=SEED, verbosity=0)
    if name == "lightgbm_l1":
        return "lightgbm"
    raise KeyError(name)


def fit_predict(name, x_train, y_train, x_valid, columns, *, save_path=None):
    model = estimator(name)
    start = time.perf_counter()
    if name == "lightgbm_l1":
        dataset = lgb.Dataset(x_train, label=y_train, feature_name=columns, free_raw_data=False)
        model = lgb.train({"objective": "regression_l1", "metric": "l1", "learning_rate": 0.05,
                           "num_leaves": 31, "min_data_in_leaf": 250, "lambda_l2": 2.0,
                           "verbosity": -1, "num_threads": THREADS, "deterministic": True,
                           "force_col_wise": True, "seed": SEED}, dataset, num_boost_round=220)
        training_seconds = time.perf_counter() - start
        start = time.perf_counter()
        prediction = model.predict(x_valid, num_threads=THREADS)
        inference_seconds = time.perf_counter() - start
        if save_path:
            model.save_model(str(save_path))
            model_bytes = save_path.stat().st_size
        else:
            model_bytes = len(model.model_to_string().encode("utf-8"))
    else:
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - start
        start = time.perf_counter()
        prediction = model.predict(x_valid)
        inference_seconds = time.perf_counter() - start
        if save_path:
            with save_path.open("wb") as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
            model_bytes = save_path.stat().st_size
        else:
            model_bytes = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    return np.maximum(np.asarray(prediction, dtype=np.float64), 0), model, {
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "model_bytes": model_bytes,
    }


def volume_zero_groups(db, training_path, series_ids):
    db.read_parquet(str(training_path)).create_view("train_grouping")
    rows = db.sql("""
        SELECT series_id, avg(units_sold) AS volume, avg((units_sold = 0)::INT) AS zero_rate
        FROM train_grouping GROUP BY series_id
    """).df()
    subset = rows[rows.series_id.isin(series_ids)].copy()
    subset["volume_tier"] = pd.qcut(subset.volume.rank(method="first"), 3,
                                    labels=["low", "medium", "high"]).astype(str)
    subset["zero_frequency"] = pd.cut(subset.zero_rate, [-0.001, 0.25, 0.5, 0.75, 1.001],
                                      labels=["<25%", "25–50%", "50–75%", "75%+"]).astype(str)
    return subset.set_index("series_id")[["volume_tier", "zero_frequency"]]


def error_segments(valid, predictions, groups):
    frame = valid[["series_id", "date", "units_sold"]].copy()
    frame["store"] = frame.series_id.str[-4:]
    frame["date_label"] = frame.date.dt.strftime("%Y-%m-%d")
    frame["month"] = frame.date.dt.strftime("%Y-%m")
    frame = frame.join(groups, on="series_id")
    result = {}
    for model, predicted in predictions.items():
        frame["absolute_error"] = np.abs(frame.units_sold.to_numpy() - predicted)
        segments = {}
        for dimension in ("store", "volume_tier", "zero_frequency", "date_label", "month"):
            rows = []
            for label, part in frame.groupby(dimension, observed=True, sort=True):
                actual = float(part.units_sold.sum())
                error = float(part.absolute_error.sum())
                rows.append({"group": str(label), "rows": int(len(part)), "actual_units": int(actual),
                             "absolute_error": error, "wape": error / actual if actual else None})
            segments["date" if dimension == "date_label" else dimension] = rows
        result[model] = segments
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-cap", type=int, default=TRAIN_CAP)
    parser.add_argument("--skip-ablation", action="store_true",
                        help="Skip the shared calendar-feature ablation after the primary comparison.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if args.train_cap < 10_000:
        parser.error("--train-cap must be at least 10,000 rows")

    frozen = json.loads(FROZEN_FEATURES.read_text(encoding="utf-8"))
    columns = frozen["selected_features"]
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    validation_meta = manifest["partitions"]["validation"]
    training_meta = manifest["partitions"]["train"]
    train_path, valid_path = FEATURE_DIR / "train.parquet", FEATURE_DIR / "validation.parquet"
    output.mkdir(parents=True)
    with duckdb.connect(config={"threads": THREADS, "memory_limit": "6GB"}) as db:
        train = db.sql("SELECT date, units_sold, " + ", ".join(f'"{name}"' for name in columns) +
                       " FROM read_parquet(?) WHERE date <= ? ORDER BY series_id, date",
                       params=[str(train_path), training_meta["end_date"]]).df()
        valid = db.sql("SELECT series_id, date, forecast_cutoff, units_sold, " +
                       ", ".join(f'"{name}"' for name in columns) +
                       " FROM read_parquet(?) ORDER BY series_id, date", params=[str(valid_path)]).df()
        if (not len(train) or not len(valid) or valid.date.max() >= HOLDOUT_START
                or str(train.date.max().date()) != training_meta["end_date"]):
            raise ValueError("Expected development-only M5 features ending before the reserved holdout")
        if (valid.date - valid.forecast_cutoff).dt.days.ne(14).any():
            raise ValueError("Validation does not use the required 14-day forecast cutoff")

        rng = np.random.default_rng(SEED)
        sample_idx = np.sort(rng.choice(len(train), size=min(len(train), args.train_cap), replace=False))
        sampled = train.iloc[sample_idx]
        y_train = sampled.units_sold.to_numpy(dtype=np.float32)
        y_valid = valid.units_sold.to_numpy(dtype=np.float64)
        groups = volume_zero_groups(db, train_path, valid.series_id.unique())
        results, predictions, ablation = {}, {}, {}
        feature_sets = {"full": columns}
        if not args.skip_ablation:
            remaining = [name for name in columns if name not in CALENDAR_FEATURES]
            if remaining and len(remaining) < len(columns):
                feature_sets["without_calendar"] = remaining

        for feature_set, selected in feature_sets.items():
            x_train = sampled[selected].to_numpy(dtype=np.float32, na_value=np.nan)
            x_valid = valid[selected].to_numpy(dtype=np.float32, na_value=np.nan)
            # Consistent explicit code for unavailable prehistory across every estimator.
            np.nan_to_num(x_train, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            np.nan_to_num(x_valid, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            for name in MODEL_NAMES:
                key = name if feature_set == "full" else f"{name}__{feature_set}"
                model_path = output / f"{key}.model"
                print(f"Fitting {key} on {len(sampled):,} rows / {len(selected)} features", flush=True)
                prediction, _, efficiency = fit_predict(name, x_train, y_train, x_valid, selected,
                                                        save_path=model_path if feature_set == "full" else None)
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Non-finite predictions from {key}")
                metrics = point_metrics(y_valid, prediction)
                policy = stocking_metrics(y_valid, prediction, UNDERAGE_COST, OVERAGE_COST)
                row = {"name": key, "family": name, "feature_set": feature_set, **metrics,
                       "signed_bias_ratio": float((prediction.sum() - y_valid.sum()) / y_valid.sum()),
                       "provisional_nsc": policy["nsc"], **efficiency}
                if feature_set == "full":
                    results[name] = row
                    predictions[name] = prediction
                else:
                    ablation[name] = row
                print(f"  WAPE {metrics['wape']:.4%}; fit {efficiency['training_seconds']:.1f}s; "
                      f"predict {efficiency['inference_seconds']:.2f}s", flush=True)
                model_path.unlink(missing_ok=True)

        error_analysis = error_segments(valid, predictions, groups)
        prediction_data = valid[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        for name, prediction in predictions.items():
            prediction_data[f"pred_{name}"] = prediction
        db.from_df(prediction_data).write_parquet(str(output / "validation_predictions.parquet"), compression="zstd")
        report = {
            "purpose": "Course comparison model benchmark and systematic analyses",
            "dataset": "Walmart M5, California FOODS_3, four stores",
            "forecast_lead_days": 14,
            "validation_start": validation_meta["start_date"],
            "validation_end": validation_meta["end_date"],
            "validation_rows": len(valid),
            "fit_through": str(train.date.max().date()),
            "training_rows_available": len(train),
            "training_rows_used": len(sampled),
            "training_sample_seed": SEED,
            "training_sample_note": "A single deterministic uniform row sample is shared by every benchmark estimator and ablation.",
            "holdout_accessed": False,
            "features": columns,
            "models": results,
            "feature_ablation": {
                "analysis": "Full frozen feature list versus removing calendar, weekday, month, SNAP, and holiday indicators.",
                "results": ablation,
            },
            "error_analysis": error_analysis,
            "efficiency": {name: {key: row[key] for key in ("training_seconds", "inference_seconds", "model_bytes")}
                           for name, row in results.items()},
            "stocking_cost_assumption": {"underage_cost": UNDERAGE_COST, "overage_cost": OVERAGE_COST,
                                         "status": "Documented project assumption: shortage 2, excess 1"},
            "library_versions": {"scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__,
                                 "xgboost": xgb.__version__, "duckdb": duckdb.__version__},
        }
        report_path = output / "report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
