import json
import sys
from datetime import date, timedelta

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from build_m5_features import OUTPUT, SCALED_FEATURES
from m5_feature_sql import feature_names
from select_m5_features import BOOSTING_ROUNDS, MODEL_PARAMS, WAPE_TOLERANCE
from split_m5_data import FORECAST_LEAD, VALID_SALES


BASELINE = tuple(feature_names(("recent_lags", "rolling_history", "calendar", "annual_history")))
ADDITIONS = {
    "lag_35": ("sales_lag_35d",),
    "extended_calendar": (
        "day_of_year", "iso_week_of_year", "is_new_years_day", "is_independence_day",
        "is_thanksgiving", "is_christmas_day",
    ),
    "static_codes": ("item_code", "store_code"),
    "target_encodings": ("item_target_mean", "store_target_mean"),
    "scaled_sales": tuple(f"{name}_scaled" for name in SCALED_FEATURES),
}
CATEGORICAL = ("day_of_week", "month", "item_code", "store_code")
REDUNDANT = {
    "sales_zero_fraction_28d": "Complement of sales_nonzero_rate_28d, including missing-history rows.",
    "category_code": "Constant within the FOODS project subset.",
}


def load_development(db, manifest):
    fit_date = date.fromisoformat(manifest["preprocessing_fit_through"])
    validation_start = date.fromisoformat(manifest["partitions"]["validation"]["start_date"])
    if (
        manifest["forecast_lead_days"] != FORECAST_LEAD
        or fit_date != validation_start - timedelta(days=FORECAST_LEAD)
    ):
        raise ValueError("The training snapshot must stop at the first validation forecast cutoff")

    predictors = (*BASELINE, *(column for group in ADDITIONS.values() for column in group))
    for role in ("train", "validation"):
        view = f"{role}_features"
        db.read_parquet(str(OUTPUT / f"{role}.parquet")).create_view(view)
        summary = db.execute(f"""
            SELECT count(*), min(date), max(date),
                   count(*) FILTER (
                       WHERE NOT coalesce(({VALID_SALES}), false)
                          OR forecast_cutoff IS DISTINCT FROM date - {FORECAST_LEAD}
                          OR preprocessing_cutoff IS DISTINCT FROM least(forecast_cutoff, ?::DATE)
                   )
            FROM {view}
        """, [fit_date]).fetchall()[0]
        spec = manifest["partitions"][role]
        expected = (spec["rows"], date.fromisoformat(spec["start_date"]), date.fromisoformat(spec["end_date"]), 0)
        if summary != expected or (role == "train" and summary[2] > fit_date):
            raise ValueError(f"Unexpected dates, cutoffs, or targets in {role}: {summary}")

    complement_mismatches, category_count, missing_categories = db.execute("""
        SELECT count(*) FILTER (
                   WHERE (sales_zero_fraction_28d IS NULL) <> (sales_nonzero_rate_28d IS NULL)
                      OR abs(sales_zero_fraction_28d + sales_nonzero_rate_28d - 1.0) > 0.000001
               ),
               count(DISTINCT category_code),
               count(*) FILTER (WHERE category_code IS NULL)
        FROM train_features
    """).fetchall()[0]
    if (complement_mismatches, category_count, missing_categories) != (0, 1, 0):
        raise ValueError("Expected the training zero fraction to be redundant and the category code to be constant")

    projection = ", ".join(f'"{name}"' for name in (*predictors, "units_sold"))
    train = db.sql(f"SELECT {projection} FROM train_features").df()
    validation = db.sql(f"SELECT {projection} FROM validation_features").df()
    for column in CATEGORICAL:
        labels = pd.CategoricalDtype(categories=sorted(train.loc[train[column] >= 0, column].unique()))
        train[column] = train[column].astype(labels)
        validation[column] = validation[column].astype(labels)
    return train, validation


def score_features(train, validation, columns):
    categories = [column for column in CATEGORICAL if column in columns]
    dataset = lgb.Dataset(train[list(columns)], label=train["units_sold"], categorical_feature=categories)
    model = lgb.train(MODEL_PARAMS, dataset, num_boost_round=BOOSTING_ROUNDS)
    actual = validation["units_sold"].to_numpy()
    predicted = np.maximum(model.predict(validation[list(columns)], num_threads=MODEL_PARAMS["num_threads"]), 0)
    absolute_error = float(np.abs(actual - predicted).sum())
    actual_units = int(actual.sum())
    return {
        "predictor_count": len(columns),
        "predictors": columns,
        "absolute_error": absolute_error,
        "actual_units": actual_units,
        "wape": absolute_error / actual_units,
        "gain_importance": dict(zip(columns, model.feature_importance(importance_type="gain").tolist())),
    }


def prune_unused_predictors(results, evaluate):
    best = min(results.values(), key=lambda result: result["wape"])
    used = tuple(column for column in best["predictors"] if best["gain_importance"][column] > 0)
    if 0 < len(used) < best["predictor_count"]:
        evaluate("best_without_zero_gain", used)


def selection_report(manifest, results, unapproved):
    best = min(results.values(), key=lambda result: result["wape"])
    selected_name, selected = min(
        ((name, result) for name, result in results.items() if result["wape"] <= best["wape"] + WAPE_TOLERANCE),
        key=lambda trial: (trial[1]["predictor_count"], trial[1]["wape"]),
    )
    return {
        "frozen": True,
        "forecast_lead_days": FORECAST_LEAD,
        "preprocessing_fit_through": manifest["preprocessing_fit_through"],
        "partitions": manifest["partitions"],
        "selection_metric": "validation_wape",
        "wape_tolerance": WAPE_TOLERANCE,
        "selection_rule": "Fewest predictors within 0.10 percentage points of the best validation WAPE.",
        "model_parameters": MODEL_PARAMS,
        "boosting_rounds": BOOSTING_ROUNDS,
        "library_versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__},
        "excluded": {
            "bookkeeping_and_label": manifest["keys_and_target"],
            "unverified_advance_availability": [
                "sell_price_observed", "planned_price", "relative_planned_price",
                "promotion_flags", "raw_event_flags",
            ],
            "redundant": REDUNDANT,
            "unapproved_candidates": unapproved,
        },
        "additional_groups_tested": ADDITIONS,
        "selected_variant": selected_name,
        "selected_features": selected["predictors"],
        "selected_categorical_features": [name for name in CATEGORICAL if name in selected["predictors"]],
        "selected_validation_wape": selected["wape"],
        "selected_feature_gain": selected["gain_importance"],
        "trials": {
            name: {key: value for key, value in result.items() if key != "gain_importance"}
            for name, result in results.items()
        },
    }


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    if tuple(manifest["selected_predictors"]) != BASELINE:
        raise ValueError("The Phase 5 baseline differs from the previously validated 17 predictors")
    unapproved = sorted(set(manifest["additional_predictor_candidates"]) - {
        column for group in ADDITIONS.values() for column in group
    } - REDUNDANT.keys())

    print("Checking the development feature tables and loading the full training prefix", file=sys.stderr)
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        train, validation = load_development(db, manifest)

    results = {}

    def evaluate(name, columns):
        print(f"Fitting {name} with {len(columns)} predictors", file=sys.stderr)
        results[name] = score_features(train, validation, columns)
        print(f"  {name} validation WAPE: {results[name]['wape']:.4%}", file=sys.stderr)

    evaluate("baseline", BASELINE)
    for name, columns in ADDITIONS.items():
        evaluate(f"baseline_plus_{name}", (*BASELINE, *columns))
    evaluate("all_audited_groups", (*BASELINE, *(column for group in ADDITIONS.values() for column in group)))

    improving_groups = [
        group for group in ADDITIONS
        if results[f"baseline_plus_{group}"]["wape"] < results["baseline"]["wape"] - WAPE_TOLERANCE
    ]
    if 1 < len(improving_groups) < len(ADDITIONS):
        evaluate("combined_improving_groups",
                 (*BASELINE, *(column for group in improving_groups for column in ADDITIONS[group])))

    prune_unused_predictors(results, evaluate)
    report = selection_report(manifest, results, unapproved)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
