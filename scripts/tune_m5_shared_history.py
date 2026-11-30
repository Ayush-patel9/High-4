"""Evaluate cross-store and holiday-aligned forecasts on M5 development only."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm
import numpy as np

from m5_experiment_protocol import choose_trial
from m5_feature_sql import build_feature_table, feature_names
from select_m5_features import EARLIER_FOLDS
from split_m5_data import FORECAST_LEAD, SPLIT_DIR, TRAIN_FILE, VALIDATION_DAYS, VALIDATION_FILE
from train_m5_models import (
    FEATURE_DIR, FITTED_PREDICTORS, FROZEN_FEATURES, OUTPUT, PROJECT,
    fit_model, load_fold, matches_feature_digest, point_metrics, predict, stocking_metrics,
)


HOLDOUT_START = date(2016, 1, 9)
FOLDS = (*EARLIER_FOLDS, date(2015, 10, 3))
ROUNDS = (140, 220)
MIN_GAIN = 0.0025
PEERS = ("other_store_history",)
NEW_FEATURES = [
    *feature_names(PEERS), "annual_calendar_sales", "annual_event_sales",
    "days_to_thanksgiving", "days_to_christmas", "days_to_new_year", "snap_CA",
]
LEARNED_CATEGORIES = ["item_id", "store_id"]
REGULARIZATION = {
    "shared_history": {"lambda_l2": 2.0, "min_data_in_leaf": 300},
    "shared_history_ids": {"lambda_l2": 3.0, "min_data_in_leaf": 400, "cat_l2": 20.0,
                           "cat_smooth": 30.0, "min_data_per_group": 200},
}
DEFAULT_REPORT = PROJECT / "reports" / "m5_shared_history_tuning.json"


def prepare_partition(db, split_dir, partition, through, columns, destination, *, comparison=False):
    roles = ("train", "validation") if comparison else ("train",)
    sales_files = {"train": TRAIN_FILE, "validation": VALIDATION_FILE}
    sales = [str(split_dir / sales_files[role]) for role in roles]
    base = FEATURE_DIR / f"{roles[-1]}.parquet"
    db.read_parquet(sales).create_view("development")
    [(invalid, duplicate)] = db.sql("""
        SELECT count(*) FILTER (WHERE date IS NULL OR date > ? OR units_sold IS NULL
               OR NOT isfinite(units_sold) OR units_sold < 0 OR item_id IS NULL
               OR store_id IS NULL OR series_id IS NULL),
               count(*) - count(DISTINCT (series_id, date))
        FROM development
    """, params=[through]).fetchall()
    if invalid or duplicate:
        raise ValueError("Development source contains invalid dates, labels, or keys")
    build_feature_table(db, PEERS)
    db.read_parquet(str(base)).create_view("base_m5")
    db.execute("""
        CREATE TEMP VIEW shared_history_join AS
        WITH dated AS (
            SELECT b.*, make_date(year(date), 11, 22) AS thanksgiving_start,
                   make_date(year(date) - 1, 11, 22) AS prior_thanksgiving_start
            FROM base_m5 b
        ), calendar AS (
            SELECT *, thanksgiving_start + ((11 - isodow(thanksgiving_start)) % 7)::INT AS thanksgiving,
                   prior_thanksgiving_start + ((11 - isodow(prior_thanksgiving_start)) % 7)::INT AS prior_thanksgiving,
                   make_date(year(date), 12, 25) AS christmas,
                   CASE WHEN month(date) = 12 THEN make_date(year(date) + 1, 1, 1)
                        ELSE make_date(year(date), 1, 1) END AS new_year
            FROM dated
        )
        SELECT b.* EXCLUDE (thanksgiving_start, prior_thanksgiving_start, thanksgiving,
                            prior_thanksgiving, christmas, new_year),
               f.other_store_sales_lag_14d, f.other_store_sales_mean_28d,
               prior.units_sold::FLOAT AS annual_calendar_sales,
               event.units_sold::FLOAT AS annual_event_sales,
               CASE WHEN abs(thanksgiving - b.date) <= 7 THEN thanksgiving - b.date END AS days_to_thanksgiving,
               CASE WHEN abs(christmas - b.date) <= 7 THEN christmas - b.date END AS days_to_christmas,
               CASE WHEN abs(new_year - b.date) <= 7 THEN new_year - b.date END AS days_to_new_year
        FROM calendar b
        LEFT JOIN features f USING (series_id, date)
        LEFT JOIN development prior
          ON prior.series_id = b.series_id AND prior.date = (b.date - INTERVAL 1 YEAR)::DATE
        LEFT JOIN development event
          ON event.series_id = b.series_id AND abs(b.thanksgiving - b.date) <= 4
         AND event.date = b.prior_thanksgiving + (b.date - b.thanksgiving)::INT
    """)
    keys = ["series_id", "date", "forecast_cutoff", "units_sold"]
    projection = ", ".join(f'"{name}"' for name in keys + columns)
    db.table("shared_history_join").project(projection).write_parquet(str(destination), compression="zstd")
    for name in ("shared_history_join", "base_m5", "development"):
        db.execute(f"DROP VIEW {name}")
    db.execute("DROP TABLE features")
    [(records, invalid)] = db.sql("""
        SELECT count(*), count(*) FILTER (WHERE date IS NULL OR date > ?
           OR forecast_cutoff IS DISTINCT FROM date - INTERVAL 14 DAY
           OR units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold < 0)
        FROM read_parquet(?)
    """, params=[through, str(destination)]).fetchall()
    if invalid or records != partition["rows"]:
        raise ValueError("Unexpected development feature coverage or forecast cutoffs")


def pooled(scores):
    return sum(row["absolute_error"] for row in scores) / sum(row["actual_units"] for row in scores)


def predict_variant(name, rounds, train, valid, original, categories, parameters):
    cols = list(dict.fromkeys(original + NEW_FEATURES))
    if name == "shared_history_ids":
        cols += LEARNED_CATEGORIES
    model = fit_model(train, cols, [column for column in categories if column in cols],
                      parameters, REGULARIZATION[name], max(rounds))
    return {count: predict(model, valid, cols, count) for count in rounds}, model


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, indent=2) + "\n")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR,
                        help="Existing development splits with the same coverage as the Phase 7 features")
    args = parser.parse_args()
    report = args.report.resolve()
    selection = report.with_name(report.stem + "_selection.json")
    if report.exists() or selection.exists():
        parser.error("Choose a fresh report path.")

    frozen_bytes = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(frozen_bytes)
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text())
    phase7 = json.loads((OUTPUT / "validation_report.json").read_text())
    original = frozen["selected_features"]
    if (not frozen["frozen"] or frozen["forecast_lead_days"] != FORECAST_LEAD
            or not matches_feature_digest(frozen_bytes, phase7["frozen_predictors_sha256"])
            or set(original) & FITTED_PREDICTORS):
        raise ValueError("Expected the audited Phase 7 predictor list")
    parts = manifest["partitions"]
    start = date.fromisoformat(parts["validation"]["start_date"])
    end = date.fromisoformat(parts["validation"]["end_date"])
    if not start <= end < HOLDOUT_START or any(f + timedelta(days=VALIDATION_DAYS - 1) >= start for f in FOLDS):
        raise ValueError("Tuning, comparison and holdout dates must be disjoint")
    parameters = phase7["point_configuration"]["parameters"]
    ref_rounds = phase7["point_configuration"]["rounds"]
    if ref_rounds != 220:
        raise ValueError("The selection gate expects the frozen 220-round reference")
    ref_key = ("reference", ref_rounds)
    cats = frozen["selected_categorical_features"] + LEARNED_CATEGORIES
    all_columns = list(dict.fromkeys(original + NEW_FEATURES + LEARNED_CATEGORIES))

    with TemporaryDirectory(prefix="m5-shared-history-") as work, duckdb.connect(
        config={"threads": 2, "memory_limit": "2GB", "temp_directory": work, "preserve_insertion_order": False},
    ) as db:
        train_features = str(Path(work) / "train.parquet")
        comparison_features = str(Path(work) / "validation.parquet")
        print("Preparing training-only history", flush=True)
        prepare_partition(db, args.split_dir, parts["train"], start - timedelta(days=1), all_columns, train_features)
        db.read_parquet(train_features).create_view("development_features")
        trials, folds = {}, []
        for first in FOLDS:
            last = first + timedelta(days=VALIDATION_DAYS - 1)
            train, valid, _, meta = load_fold(db, all_columns, cats, first, last)
            folds.append(meta)
            print(f"{first} to {last}, fit through {meta['fit_through']}", flush=True)
            actual = valid["units_sold"].to_numpy()
            ref = fit_model(train, original, frozen["selected_categorical_features"], parameters, {}, ref_rounds)
            ref_hat = predict(ref, valid, original, ref_rounds)
            forecasts = {ref_key: ref_hat}
            for name in REGULARIZATION:
                model_hats, _ = predict_variant(name, ROUNDS, train, valid, original, cats, parameters)
                for count, forecast in model_hats.items():
                    forecasts[name, count] = forecast
                    forecasts[name + "_blend", count] = 0.5 * forecast + 0.5 * ref_hat
            for key, forecast in forecasts.items():
                score = point_metrics(actual, forecast)
                trials.setdefault(key, []).append(score)
                print(f"  {key[0]} {key[1]}: {score['wape']:.4%}", flush=True)
            del train, valid, ref, forecasts
        validated_candidate = choose_trial(trials)
        selected = validated_candidate if pooled(trials[ref_key]) - pooled(trials[validated_candidate]) >= MIN_GAIN else ref_key
        contender = min((key for key in trials if key != ref_key), key=lambda key: (pooled(trials[key]), key[1], key[0]))
        decision = {
            "selection": selected, "best_pooled_challenger": contender, "folds": folds,
            "rule": "Minimum pooled WAPE with a 0.25 pp minimum gain and at most 0.25 pp regression per fold.",
            "trials": [{"variant": name, "rounds": count, "pooled_wape": pooled(scores), "fold_scores": scores}
                       for (name, count), scores in trials.items()],
        }
        write_json(selection, decision)
        print(f"Frozen selection: {selected}; best challenger: {contender}", flush=True)

        # Attach the latest validation partitions only after persisting the choice.
        prepare_partition(db, args.split_dir, parts["validation"], end, all_columns, comparison_features, comparison=True)
        db.execute("DROP VIEW development_features")
        db.read_parquet([train_features, comparison_features]).create_view("development_features")
        train, valid, _, meta = load_fold(db, all_columns, cats, start, end)
        if meta["validation_rows"] != parts["validation"]["rows"] or meta["fit_through"] != manifest["preprocessing_fit_through"]:
            raise ValueError("Unexpected latest validation coverage")
        actual = valid["units_sold"].to_numpy()
        ref = fit_model(train, original, frozen["selected_categorical_features"], parameters, {}, ref_rounds)
        ref_hat = predict(ref, valid, original, ref_rounds)
        latest = []
        costs = phase7["stocking_cost"]
        for name, count in dict.fromkeys((ref_key, selected, contender)):
            if name == "reference":
                forecast = ref_hat
            else:
                variant = name.removesuffix("_blend")
                predictions, _ = predict_variant(variant, (count,), train, valid, original, cats, parameters)
                forecast = predictions[count]
                if name.endswith("_blend"):
                    forecast = 0.5 * forecast + 0.5 * ref_hat
            latest.append({
                "variant": name, "rounds": count, **point_metrics(actual, forecast),
                "signed_bias_ratio": float((forecast - actual).sum() / actual.sum()),
                "q_equal_y_hat": stocking_metrics(actual, forecast, costs["underage_cost"], costs["overage_cost"]),
            })
            print(f"Latest development {name} {count}: {latest[-1]['wape']:.4%}", flush=True)
        write_json(report, {
            **decision, "latest_development": {**meta, "scores": latest},
            "forecast_lead_days": FORECAST_LEAD, "holdout_read": False,
            "new_predictors": NEW_FEATURES,
            "limitations": ["The latest validation previously informed feature work.",
                            "Stocking cost weights are provisional."],
            "versions": {"duckdb": duckdb.__version__, "lightgbm": lightgbm.__version__, "numpy": np.__version__},
        })
        print(f"Saved {report}", flush=True)


if __name__ == "__main__":
    main()
