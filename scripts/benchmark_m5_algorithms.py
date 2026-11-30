"""Compare regression pipelines, prediction errors and efficiency on development data."""

import argparse
import hashlib
import json
import pickle
import platform
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from build_m5_features import EXTRA_FEATURES, GROUPS
from m5_feature_sql import build_feature_table
from prepare_m5_development import EXPERIMENT_SPLIT_DIR
from select_m5_features import EARLIER_FOLDS
from split_m5_data import FORECAST_LEAD, TRAIN_FILE, VALIDATION_FILE, VALID_SALES
from train_m5_models import FROZEN_FEATURES
from m5_metrics import (DEFAULT_UNDERAGE_COST, DEFAULT_OVERAGE_COST,
                        point_metrics, stocking_metrics, stock_quantity)


SEED = 42
THREADS = 2
HOLDOUT_START = date(2016, 1, 9)


def model_suite():
    """All settings are fixed before running. No validation-based tuning."""
    def imputer():
        return SimpleImputer(strategy="median", keep_empty_features=True)

    def tree_pipeline(estimator):
        return make_pipeline(imputer(), estimator)
    return {
        "ridge": make_pipeline(imputer(), StandardScaler(), Ridge(alpha=10)),
        "pca_ridge": make_pipeline(imputer(), StandardScaler(),
                                   PCA(n_components=0.95, svd_solver="full"), Ridge(alpha=10)),
        "decision_tree": tree_pipeline(DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=20, random_state=SEED)),
        "random_forest": tree_pipeline(RandomForestRegressor(
            n_estimators=60, max_depth=14, min_samples_leaf=20,
            max_features=0.8, n_jobs=THREADS, random_state=SEED)),
        "adaboost": tree_pipeline(AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=4, min_samples_leaf=20),
            n_estimators=60, learning_rate=0.05, loss="linear", random_state=SEED)),
        "gradient_boosting": tree_pipeline(GradientBoostingRegressor(
            loss="absolute_error", n_estimators=100, learning_rate=0.05,
            max_depth=3, min_samples_leaf=20, random_state=SEED)),
        "lightgbm": tree_pipeline(LGBMRegressor(
            objective="regression_l1", n_estimators=100, learning_rate=0.05,
            num_leaves=31, min_child_samples=20, n_jobs=THREADS,
            deterministic=True, force_col_wise=True, verbosity=-1, random_state=SEED)),
        "xgboost": tree_pipeline(XGBRegressor(
            objective="reg:absoluteerror", n_estimators=100, learning_rate=0.05,
            max_depth=6, min_child_weight=20, tree_method="hist", n_jobs=THREADS, random_state=SEED)),
    }


def validate_source(db, manifest):
    if manifest["forecast_lead_days"] != FORECAST_LEAD:
        raise ValueError("Expected the 14-day protocol")
    if date.fromisoformat(manifest["holdout"]["start_date"]) != HOLDOUT_START:
        raise ValueError("Unexpected M5 holdout boundary")
    invalid, duplicate = db.sql(f"""SELECT count(*) FILTER (WHERE date IS NULL
        OR date >= DATE '2016-01-09' OR series_id IS NULL OR item_id IS NULL OR store_id IS NULL
        OR NOT coalesce(({VALID_SALES}), false)),
        count(*) - count(DISTINCT (series_id, date)) FROM development""").fetchall()[0]
    if invalid or duplicate:
        raise ValueError("Invalid, duplicate, or holdout rows in development input")
    for role in ("train", "validation"):
        expected = manifest["development"][role]
        stats = db.sql("""SELECT count(*), min(date), max(date), count(DISTINCT date)
            FROM development WHERE date BETWEEN ?::DATE AND ?::DATE""",
            params=[expected["start_date"], expected["end_date"]]).fetchall()[0]
        if stats != (expected["rows"], date.fromisoformat(expected["start_date"]),
                     date.fromisoformat(expected["end_date"]), expected["days"]):
            raise ValueError("Development coverage differs from its manifest")


def fold_frames(db, columns, start, sample_rows):
    end = start + timedelta(days=41)
    cutoff = start - timedelta(days=FORECAST_LEAD)
    names = ", ".join('"' + column + '"' for column in columns)
    # Hash ordering gives all estimators the same bounded sample regardless of scan order.
    train = db.sql(f"""SELECT series_id, date, units_sold, {names}
        FROM features WHERE date <= ?
        ORDER BY hash(series_id, date, {SEED}), series_id, date LIMIT {int(sample_rows)}""",
        params=[cutoff]).df()
    validation = db.sql(f"""SELECT f.series_id, f.date, f.units_sold, {names}, p.store_id,
        CASE WHEN p.mean_sales < 1 THEN '<1' WHEN p.mean_sales < 5 THEN '1 to <5' ELSE '5+' END AS volume,
        CASE WHEN p.zero_rate < 0.25 THEN '<25%' WHEN p.zero_rate < 0.75 THEN '25 to <75%'
             ELSE '75%+' END AS zero_frequency
        FROM features f JOIN (
            SELECT series_id, any_value(store_id) AS store_id, avg(units_sold) AS mean_sales,
                   avg((units_sold = 0)::INT) AS zero_rate
            FROM development WHERE date <= ? GROUP BY series_id
        ) p USING (series_id)
        WHERE f.date BETWEEN ? AND ? ORDER BY series_id, date""",
        params=[cutoff, start, end]).df()
    if train.empty or validation.empty or validation.date.nunique() != 42:
        raise ValueError("Incomplete training history or validation dates")
    total, eligible = db.sql("""SELECT count(*),
        count(*) FILTER (WHERE series_id IN (SELECT series_id FROM development WHERE date <= ?))
        FROM development WHERE date BETWEEN ? AND ?""", params=[cutoff, start, end]).fetchall()[0]
    if len(validation) != eligible:
        raise ValueError("Scored validation rows differ from eligibility rule")
    meta = {"start": str(start), "end": str(end), "fit_through": str(cutoff),
            "sample_rows": len(train), "validation_rows": len(validation),
            "excluded_validation_rows": total - eligible,
            "sample_sha256": hashlib.sha256(
                train[["series_id", "date"]].to_csv(index=False).encode()).hexdigest()}
    return train, validation, meta


def diagnostics(frame, predicted):
    actual = frame.units_sold.to_numpy(dtype=np.float64)
    stock = stocking_metrics(actual, predicted)
    return {
        **point_metrics(actual, predicted), "mae": float(np.abs(actual - predicted).mean()),
        "signed_bias_units": float((predicted - actual).sum()),
        "short_units": stock["understock_units"], "excess_units": stock["overstock_units"],
        "nsc": stock["nsc"],
        "integer_forecast_policy": stocking_metrics(actual, stock_quantity(predicted)),
    }


def group_errors(frame, forecast):
    scored = frame[["date", "store_id", "volume", "zero_frequency", "units_sold"]].copy()
    scored["units_sold"] = scored.units_sold.astype("float64")
    forecast = np.asarray(forecast, dtype=np.float64)
    scored["prediction"] = forecast
    scored["absolute_error"] = np.abs(forecast - scored.units_sold)
    scored["signed_error"] = forecast - scored.units_sold
    groups = {}
    for key in ("store_id", "volume", "zero_frequency"):
        rows = []
        for label, part in scored.groupby(key, observed=True):
            actual = float(part.units_sold.sum())
            error = float(part.absolute_error.sum())
            rows.append({"group": str(label), "rows": len(part), "actual_units": actual,
                         "absolute_error": error, "signed_error": float(part.signed_error.sum()),
                         "wape": error / actual if actual else None,
                         "error_share": float(error / scored.absolute_error.sum()) if scored.absolute_error.sum() else 0})
        groups[key] = rows
    daily = scored.groupby("date", observed=True)[["units_sold", "prediction", "absolute_error", "signed_error"]].sum()
    # Quantile-bin means summarize calibration. Absolute errors are always computed before aggregation.
    scored["bin"] = pd.qcut(scored.prediction.rank(method="first"), q=min(10, len(scored)), labels=False)
    calibration = [{"actual": float(p.units_sold.mean()), "predicted": float(p.prediction.mean()), "rows": len(p)}
                   for _, p in scored.groupby("bin", observed=True)]
    return {"groups": groups, "daily": [
        {"date": str(day.date()), **{name: float(value) for name, value in row.items()}}
        for day, row in daily.iterrows()], "calibration": calibration}


def benchmark(db, columns, starts, sample_rows, destination):
    records = []
    for start in starts:
        train, valid, meta = fold_frames(db, columns, start, sample_rows)
        x, y = train[columns], train.units_sold
        xv = valid[columns]
        predictions = valid[["series_id", "date", "units_sold"]].copy()
        predictions["forecast_cutoff"] = predictions.date - pd.Timedelta(days=FORECAST_LEAD)
        with threadpool_limits(limits=THREADS):
            for name, model in model_suite().items():
                started = perf_counter()
                model.fit(x, y)
                fit_seconds = perf_counter() - started
                durations = []
                for _ in range(3):
                    started = perf_counter()
                    forecast = np.maximum(np.asarray(model.predict(xv), dtype=np.float64), 0)
                    durations.append(perf_counter() - started)
                if not np.isfinite(forecast).all():
                    raise ValueError(f"Nonfinite predictions from {name}")
                model_file = destination / f"{start}_{name}.pkl"
                with model_file.open("xb") as output:
                    pickle.dump(model, output, protocol=5)
                stats = {
                    "model": name, "fold": meta, "metrics": diagnostics(valid, forecast),
                    "fit_seconds": fit_seconds, "predict_seconds": float(np.median(durations)),
                    "model_bytes": model_file.stat().st_size, **group_errors(valid, forecast),
                }
                if name == "pca_ridge":
                    pca = model.named_steps["pca"]
                    stats["pca"] = {"components": int(pca.n_components_),
                                    "retained_variance": float(pca.explained_variance_ratio_.sum()),
                                    "variance_ratio": pca.explained_variance_ratio_.tolist()}
                records.append(stats)
                predictions[name] = forecast
                print(f"{start} {name}: WAPE {stats['metrics']['wape']:.2%}, fit {fit_seconds:.2f}s", flush=True)
        db.from_df(predictions).write_parquet(str(destination / f"{start}_predictions.parquet"), compression="zstd")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=EXPERIMENT_SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-rows", type=int, default=50_000)
    args = parser.parse_args()
    if args.sample_rows < 100:
        parser.error("Use at least 100 training rows")
    if args.output_dir.exists():
        parser.error("Choose a fresh output directory")
    manifest_path = args.split_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    latest = date.fromisoformat(manifest["development"]["validation"]["start_date"])
    starts = (*EARLIER_FOLDS, latest)
    if latest != date(2015, 11, 28):
        raise ValueError("Unexpected latest comparison window")
    columns = json.loads(FROZEN_FEATURES.read_text())["selected_features"]
    files = [args.split_dir / part for part in (TRAIN_FILE, VALIDATION_FILE)]
    args.output_dir.mkdir(parents=True)
    with duckdb.connect(config={"threads": THREADS, "memory_limit": "2GB",
                               "temp_directory": str(args.output_dir / "spill")}) as db:
        db.read_parquet([str(file) for file in files]).create_view("development")
        validate_source(db, manifest)
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        records = benchmark(db, columns, starts, args.sample_rows, args.output_dir)
    report = {
        "evaluation": "development", "holdout_read": False,
        "stocking_cost": {"underage_cost": DEFAULT_UNDERAGE_COST, "overage_cost": DEFAULT_OVERAGE_COST,
                         "normalizer": "total observed units sold", "operational_rounding": "ceiling"},
        "protocol": {"seed": SEED, "threads": THREADS, "sample_limit": args.sample_rows,
                     "forecast_lead": FORECAST_LEAD, "predictors": columns,
                     "models": {name: {key: str(value) for key, value in model.get_params().items()}
                                for name, model in model_suite().items()},
                     "preprocessing": "Median imputation fitted on sampled training only. Ridge/PCA additionally use training-only scaling. Tree benchmarks use numeric calendar fields.",
                     "cost_assumption": "Project NSC=(2*short+excess)/actual; q=y_hat comparator; operational q=ceil(max(y_hat,0))",
                     "analyses": ["prediction visualization", "efficiency", "error analysis"],
                     "inference": "Median of three full-block predictions, including preprocessing and clipping",
                     "limitations": [
                         "Bounded training sample; compare within this suite. Full-data reference and ensemble use different budgets.",
                         "Fixed settings, no claim of optimal tuning. Latest block previously informed feature work.",
                         "Volume bands use per-series training history through the first forecast cutoff.",
                         "Training time measured once on this machine; model size is the complete pickled pipeline.",
                         "Calendar features are numeric in these benchmarks. The reference uses categorical weekday/month.",
                         "Predicted-actual bin means can hide dispersion. WAPE uses individual-row errors.",
                     ]},
        "source_sha256": {str(file.relative_to(args.split_dir)): hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": np.__version__, "pandas": pd.__version__, "duckdb": duckdb.__version__,
                     "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__},
        "records": records,
    }
    (args.output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output_dir / 'benchmark_report.json'}")


if __name__ == "__main__":
    main()
