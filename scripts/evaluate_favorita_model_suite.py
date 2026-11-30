"""Evaluate the project model suite on the Favorita transfer-test window.

Uses the same deterministic 40% series subset, 14-day feature recipe, temporal
boundaries, and test rows as the retail-transfer-check branch. Model settings
come unchanged from the project comparison benchmark; a shared 250,000-row training
sample keeps the eight model-family comparison within the established protocol.
"""

import argparse
import hashlib
import json
import pickle
from datetime import timedelta
from pathlib import Path
import time

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from build_m5_features import EXTRA_FEATURES, GROUPS
from m5_feature_sql import build_feature_table
from train_m5_models import stocking_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "favorita_stores_1D_autogluon.parquet"
EXPECTED_SHA256 = "67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b"
SEED = 42
THREADS = 6
TRAIN_CAP = 250_000
UNDERAGE_COST = 2.0
OVERAGE_COST = 1.0
MODEL_NAMES = (
    "pca_ridge", "decision_tree", "random_forest", "adaboost",
    "gradient_boosting", "hist_gradient_boosting", "xgboost", "lightgbm_l1",
)
FEATURE_COLUMNS = [
    "sales_lag_14d", "sales_lag_21d", "sales_lag_28d", "sales_lag_42d",
    "sales_lag_56d", "sales_mean_7d", "sales_mean_28d", "sales_mean_56d",
    "sales_std_28d", "sales_nonzero_rate_28d", "sales_observed_days_28d",
    "day_of_week", "month", "day_of_month", "sales_lag_364d",
    "sales_annual_mean_15d", "day_of_year", "iso_week_of_year",
    "is_new_years_day", "is_thanksgiving", "is_christmas_day",
]


def estimator(name):
    """Return a model with the project's fixed comparison-benchmark settings."""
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
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=100, random_state=SEED),
            n_estimators=35, learning_rate=0.05, loss="linear", random_state=SEED)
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


def fit_predict(name, x_train, y_train, x_test, columns):
    """Fit one fixed estimator and return clipped forecasts and run timings."""
    model = estimator(name)
    started = time.perf_counter()
    if name == "lightgbm_l1":
        dataset = lgb.Dataset(x_train, label=y_train, feature_name=columns, free_raw_data=False)
        model = lgb.train({"objective": "regression_l1", "metric": "l1", "learning_rate": 0.05,
                           "num_leaves": 31, "min_data_in_leaf": 250, "lambda_l2": 2.0,
                           "verbosity": -1, "num_threads": THREADS, "deterministic": True,
                           "force_col_wise": True, "seed": SEED}, dataset, num_boost_round=220)
        training_seconds = time.perf_counter() - started
        started = time.perf_counter()
        raw_prediction = model.predict(x_test, num_threads=THREADS)
        inference_seconds = time.perf_counter() - started
        model_bytes = len(model.model_to_string().encode("utf-8"))
    else:
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - started
        started = time.perf_counter()
        raw_prediction = model.predict(x_test)
        inference_seconds = time.perf_counter() - started
        model_bytes = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    return np.maximum(np.asarray(raw_prediction, dtype=np.float64), 0), {
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "model_bytes": model_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-cap", type=int, default=TRAIN_CAP)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output_dir.resolve()
    if not source.is_file():
        parser.error(f"Favorita source file does not exist: {source}")
    if output.exists():
        parser.error(f"Choose a fresh output directory: {output}")
    if args.train_cap < 10_000:
        parser.error("--train-cap must be at least 10,000 rows")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Unexpected Favorita source checksum: {digest}")

    output.mkdir(parents=True)
    report = {
        "dataset": "AutoGluon FEV Favorita Stores 1D",
        "source_url": "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main/favorita_stores/1D/train-00000-of-00001.parquet",
        "source_sha256": digest,
        "series_sampling": "First round(40% * total series) after ORDER BY sha256(id), id; same as origin/feature/retail-transfer-check",
        "forecast_lead_days": 14,
        "training_sample_seed": SEED,
        "training_rows_cap": args.train_cap,
        "training_sampling": "One deterministic uniform sample shared by every estimator.",
        "feature_columns": FEATURE_COLUMNS,
        "feature_protocol": "Same 21 cutoff-safe sales-history/calendar predictors as the fixed LightGBM transfer check; realized promotion, oil, and holiday covariates excluded.",
        "model_settings": "Unchanged settings from scripts/benchmark_retail_models.py.",
        "test_protocol": "Fit on eligible rows through 2017-01-03 only. Test forecasts use observed sales history through each target date minus 14 days. No tuning or model selection on the test labels.",
        "stocking_cost_assumption": {"underage_cost": UNDERAGE_COST, "overage_cost": OVERAGE_COST,
                                     "status": "Provisional project convention; 2:1 costs."},
        "models": {},
    }

    with duckdb.connect(config={"threads": 6, "memory_limit": "6GB",
                                "temp_directory": str(output / "spill")}) as db:
        db.read_parquet(str(source)).create_view("raw")
        ids = db.sql("SELECT id FROM raw ORDER BY sha256(id), id").df().id.tolist()
        if len(ids) != db.sql("SELECT count(DISTINCT id) FROM raw").fetchall()[0][0]:
            raise ValueError("Source IDs must be unique")
        selected_count = round(0.4 * len(ids))
        selected = pd.DataFrame({"id": ids[:selected_count]})
        db.register("selected_ids", selected)
        mismatch = db.sql("""SELECT count(*) FROM raw JOIN selected_ids USING(id)
            WHERE len(timestamp) != len(sales) OR len(timestamp)=0""").fetchall()[0][0]
        if mismatch:
            raise ValueError("Favorita timestamp and sales vectors are misaligned")

        start, end, day_count, source_rows = db.sql("""SELECT
            min(list_extract(timestamp, 1))::DATE,
            max(list_extract(timestamp, list_count(timestamp)))::DATE,
            min(list_count(timestamp)), sum(list_count(timestamp))
            FROM raw""").fetchall()[0]
        max_days, min_days = db.sql("SELECT max(list_count(timestamp)), min(list_count(timestamp)) FROM raw").fetchall()[0]
        if min_days != max_days or not start or not end:
            raise ValueError("Expected complete, equal-length daily timelines")
        days = (end - start).days + 1
        if days != day_count:
            raise ValueError("Expected a complete daily source timeline")
        holdout_days = round(0.1 * days)
        test_start = end - timedelta(days=holdout_days - 1)
        validation_start = test_start - timedelta(days=42)
        fit_through = validation_start - timedelta(days=14)
        if (str(test_start), str(end), str(fit_through)) != ("2017-02-28", "2017-08-15", "2017-01-03"):
            raise ValueError("Window boundaries differ from the teammate's Favorita evaluation")

        db.execute("""CREATE TEMP TABLE development AS
            SELECT id AS series_id, family AS item_id, store_nbr::VARCHAR AS store_id,
                   unnest(timestamp)::DATE AS date, unnest(sales)::DOUBLE AS units_sold,
                   NULL::FLOAT AS snap_CA
            FROM raw JOIN selected_ids USING(id)""")
        nrows, unique_rows, invalid = db.sql("""SELECT count(*), count(DISTINCT (series_id,date)),
            count(*) FILTER (WHERE date IS NULL OR units_sold IS NULL
                OR NOT isfinite(units_sold) OR units_sold < 0)
            FROM development""").fetchall()[0]
        if nrows != unique_rows or invalid:
            raise ValueError("Invalid or duplicate rows in selected Favorita series")
        actual_source_rows = db.sql("SELECT count(*) FROM development").fetchall()[0][0]
        report.update({
            "source_series": len(ids), "selected_series": selected_count,
            "selected_series_fraction": selected_count / len(ids),
            "source_daily_rows": source_rows, "selected_daily_rows": actual_source_rows,
            "source_start": str(start), "source_end": str(end),
            "fit_through": str(fit_through), "test_start": str(test_start),
            "test_end": str(end), "reserved_holdout_days": holdout_days,
        })
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        lag_mismatch = db.sql("""SELECT count(*) FROM features f LEFT JOIN development h
            ON f.series_id=h.series_id AND h.date=f.date-14
            WHERE f.sales_lag_14d IS DISTINCT FROM h.units_sold::FLOAT""").fetchall()[0][0]
        if lag_mismatch:
            raise ValueError(f"Lag-14 feature alignment failed for {lag_mismatch} rows")

        projection = ",".join(f'"{name}"' for name in FEATURE_COLUMNS)
        train = db.sql(f"""SELECT series_id,date,units_sold,{projection} FROM features
            WHERE date BETWEEN DATE '{start}' AND DATE '{fit_through}'
            ORDER BY series_id,date""").df()
        test = db.sql(f"""SELECT series_id,store_id,date,units_sold,{projection} FROM features
            WHERE date BETWEEN DATE '{test_start}' AND DATE '{end}'
            ORDER BY series_id,date""").df()
        if train.empty or test.empty or train.date.max().date() != fit_through:
            raise ValueError("Missing training or test rows, or unexpected training cutoff")
        rng = np.random.default_rng(SEED)
        indices = np.sort(rng.choice(len(train), size=min(len(train), args.train_cap), replace=False))
        sampled = train.iloc[indices]
        x_train = sampled[FEATURE_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)
        x_test = test[FEATURE_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)
        np.nan_to_num(x_train, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        np.nan_to_num(x_test, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        y_train = sampled.units_sold.to_numpy(dtype=np.float32)
        y_test = test.units_sold.to_numpy(dtype=np.float64)
        if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
            raise ValueError("Nonfinite labels in training or test")

        predictions = test[["series_id", "store_id", "date", "units_sold"]].copy()
        predictions["forecast_cutoff"] = predictions.date - pd.Timedelta(days=14)
        report["training_rows_available"] = len(train)
        report["training_rows_used"] = len(sampled)
        report["test_rows"] = len(test)
        report["excluded_test_rows"] = 0
        for name in MODEL_NAMES:
            print(f"Fitting {name} on {len(sampled):,} training rows; scoring {len(test):,} test rows", flush=True)
            prediction, efficiency = fit_predict(name, x_train, y_train, x_test,
                                                  FEATURE_COLUMNS)
            if prediction.shape != y_test.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid predictions from {name}")
            policy = stocking_metrics(y_test, prediction, UNDERAGE_COST, OVERAGE_COST, allow_fractional=True)
            actual_sales = float(y_test.sum())
            absolute_error = float(np.abs(y_test - prediction).sum())
            record = {
                "rows": len(y_test),
                "actual_sales": actual_sales,
                "absolute_error": absolute_error,
                "wape": absolute_error / actual_sales if actual_sales else None,
                "mae": float(np.abs(y_test - prediction).mean()),
                "rmse": float(np.sqrt(np.mean(np.square(y_test - prediction)))),
                "signed_bias_units": float(prediction.sum() - y_test.sum()),
                "signed_bias_ratio": float((prediction.sum() - y_test.sum()) / y_test.sum()),
                "understock_units": policy["understock_units"],
                "overstock_units": policy["overstock_units"],
                "stocked_units": policy["stocked_units"],
                "provisional_nsc": ((UNDERAGE_COST * policy["understock_units"]
                                      + OVERAGE_COST * policy["overstock_units"])
                                     / actual_sales if actual_sales else None),
                **efficiency,
            }
            report["models"][name] = record
            predictions[f"pred_{name}"] = prediction
            print(f"{name}: WAPE {record['wape']:.4%}, NSC {record['provisional_nsc']:.4f}, "
                  f"fit {record['training_seconds']:.1f}s", flush=True)

        predictions_file = output / "test_predictions.parquet"
        db.from_df(predictions).write_parquet(str(predictions_file), compression="zstd")
        report["test_predictions_file"] = predictions_file.name
        report["note"] = ("Model-family LightGBM uses the project comparison benchmark settings and 250,000-row cap; "
                          "the teammate's separate reference LightGBM used its own 63-leaf configuration on all "
                          "925,248 available training rows, so its score is not expected to match exactly.")
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
