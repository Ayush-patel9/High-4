"""Bounded development experiment. Never reads a holdout partition.

Select on earlier rolling windows; freeze before scoring latest development.
The latest block was used by prior feature selection: it is NOT an unbiased test.
"""
import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np

from build_m5_features import EXTRA_FEATURES, GROUPS
from m5_feature_sql import build_feature_table, historical
from m5_experiment_protocol import choose_trial
from prepare_m5_development import EXPERIMENT_SPLIT_DIR
from select_m5_features import EARLIER_FOLDS
from split_m5_data import FORECAST_LEAD, SPLIT_DIR, TRAIN_FILE, VALIDATION_FILE, VALIDATION_DAYS
from train_m5_models import FROZEN_FEATURES, fit_model, load_fold, predict, point_metrics, stocking_metrics


def weekday_history(aggregate, weeks):
    return f"""({aggregate} OVER (
        PARTITION BY series_id, isodow(date) ORDER BY date
        RANGE BETWEEN INTERVAL {14 + 7 * (weeks - 1)} DAY PRECEDING
                  AND INTERVAL 14 DAY PRECEDING))::FLOAT"""


NEW_FEATURES = {
    "weekday_mean_8w": weekday_history("avg(units_sold)", 8),
    "weekday_mean_16w": weekday_history("avg(units_sold)", 16),
    "weekday_median_8w": weekday_history("median(units_sold)", 8),
    "weekday_observations_8w": weekday_history("count(units_sold)", 8),
    "sales_median_28d": historical("median(units_sold)", 41),
    "sales_mean_84d": historical("avg(units_sold)", 97),
}
ROUNDS = (220, 440)
VARIANTS = {
    "reference": {"features": "original", "changes": {}},
    "seasonal_l1": {"features": "expanded", "changes": {}},
    "seasonal_recent_l1": {"features": "expanded", "changes": {"weight_half_life_days": 365}},
    "seasonal_poisson": {"features": "expanded", "changes": {"objective": "poisson"}},
}


def build_experiment_features(db):
    build_feature_table(db, GROUPS, {**EXTRA_FEATURES, **NEW_FEATURES})
    db.execute("CREATE TEMP VIEW development_features AS SELECT *, date - 14 AS forecast_cutoff FROM features")


def check_validation_coverage(validation, expected):
    dates = validation["date"]
    start = date.fromisoformat(expected["start_date"])
    end = date.fromisoformat(expected["end_date"])
    if (
        len(validation) != expected["rows"]
        or dates.nunique() != (end - start).days + 1
        or dates.nunique() != expected["days"]
        or dates.min().date() != start
        or dates.max().date() != end
    ):
        raise ValueError("Scored validation rows or dates differ from the split manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models/m5_experiment"))
    parser.add_argument("--split-dir", type=Path,
                        help="Directory containing manifest.json and the development partitions")
    args = parser.parse_args()
    split_dir = args.split_dir
    if split_dir is None:
        split_dir = EXPERIMENT_SPLIT_DIR if EXPERIMENT_SPLIT_DIR.exists() else SPLIT_DIR
    development_files = [str(split_dir / path) for path in (TRAIN_FILE, VALIDATION_FILE)]
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    split = json.loads((split_dir / "manifest.json").read_text())
    frozen = json.loads(FROZEN_FEATURES.read_text())
    start = date.fromisoformat(split["development"]["validation"]["start_date"])
    end = date.fromisoformat(split["development"]["validation"]["end_date"])
    holdout_start = date.fromisoformat(split["holdout"]["start_date"])
    if end >= holdout_start or any(s + timedelta(days=VALIDATION_DAYS-1) >= start for s in EARLIER_FOLDS):
        raise ValueError("Overlapping tuning/comparison/holdout windows")
    original = frozen["selected_features"]
    expanded = list(dict.fromkeys(original + list(NEW_FEATURES) + ["item_id", "store_id", "snap_CA"]))
    categorical = frozen["selected_categorical_features"] + ["item_id", "store_id"]
    parameters = {**frozen["model_parameters"], "num_leaves": 63, "min_data_in_leaf": 200}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".m5-experiment-") as work, duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "temp_directory": str(Path(work)/"spill")}
    ) as db:
        staged = Path(work)/"results"
        staged.mkdir()
        db.read_parquet(development_files).create_view("development")
        # Fail closed rather than silently filtering a contaminated input.
        if db.sql("SELECT count(*) FROM development WHERE date >= ?", params=[holdout_start]).fetchall()[0][0]:
            raise ValueError("Development input contains holdout dates")
        if db.sql("SELECT count(*) - count(DISTINCT (series_id, date)) FROM development").fetchall()[0][0]:
            raise ValueError("Duplicate development keys")
        if db.sql("SELECT count(*) FROM development WHERE units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold < 0").fetchall()[0][0]:
            raise ValueError("Invalid development labels")
        build_experiment_features(db)
        trials, folds = {}, []
        for fold_start in EARLIER_FOLDS:
            train, valid, _, meta = load_fold(db, expanded, categorical, fold_start, fold_start + timedelta(days=VALIDATION_DAYS-1))
            folds.append(meta)
            y = valid.units_sold.to_numpy()
            for name, spec in VARIANTS.items():
                columns = original if spec["features"] == "original" else expanded
                cats = [c for c in categorical if c in columns]
                grid = (220,) if name == "reference" else ROUNDS
                model = fit_model(train, columns, cats, parameters, spec["changes"], max(grid))
                for rounds in grid:
                    scores = point_metrics(y, predict(model, valid, columns, rounds))
                    trials.setdefault((name, rounds), []).append(scores)
                    print(f"{fold_start} {name} {rounds}: {scores['wape']:.4%}", flush=True)
            del train, valid
        selected, rounds = choose_trial(trials)
        spec = VARIANTS[selected]
        columns = original if spec["features"] == "original" else expanded
        selection = {"variant": selected, "rounds": rounds, "predictors": columns,
                     "parameters": {**parameters, **spec["changes"]},
                     "rule": "Minimum pooled WAPE; no earlier fold >0.25 percentage points worse than reference",
                     "folds": folds, "trials": [{"variant": n, "rounds": r, "folds": s} for (n,r),s in trials.items()]}
        # Selection is serialized before any latest-block labels are scored.
        (staged/"selection.json").write_text(json.dumps(selection, indent=2)+"\n")
        print(f"Frozen selection: {selected}, {rounds} rounds", flush=True)
        train, valid, categories, meta = load_fold(db, expanded, categorical, start, end)
        check_validation_coverage(valid, split["development"]["validation"])
        y = valid.units_sold.to_numpy()
        predictions = valid[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        results = {}
        for name, cols, changes, count in (("reference", original, {}, 220), ("selected", columns, spec["changes"], rounds)):
            model = fit_model(train, cols, [c for c in categorical if c in cols], parameters, changes, count)
            forecast = predict(model, valid, cols, count)
            predictions[f"y_hat_{name}"] = forecast
            predictions[f"q_equal_y_hat_{name}"] = forecast
            results[name] = {**point_metrics(y, forecast), "signed_bias_units": float((forecast-y).sum()),
                             "q_equal_y_hat": stocking_metrics(y, forecast, 2, 1)}
            model.save_model(str(staged/f"{name}_model.txt"))
            print(f"Latest development {name}: {results[name]['wape']:.4%}", flush=True)
        db.from_df(predictions).write_parquet(str(staged/"validation_predictions.parquet"), compression="zstd")
        input_hashes = {}
        for p in development_files:
            with open(p, "rb") as source:
                input_hashes[Path(p).name] = hashlib.file_digest(source, "sha256").hexdigest()
        report = {"latest_development": meta, "results": results, "categorical_values": categories,
                  "limitations": ["Latest development was used by previous feature selection; not an untouched test.",
                                   "NSC uses provisional underage=2, overage=1, normalized by observed units.",
                                   "Observed sales are not uncensored demand; no stockout labels."],
                  "holdout_read": False, "forecast_lead_days": FORECAST_LEAD,
                  "versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__, "numpy": np.__version__},
                  "input_sha256": input_hashes}
        (staged/"validation_report.json").write_text(json.dumps(report, indent=2)+"\n")
        staged.rename(output)


if __name__ == "__main__":
    main()
