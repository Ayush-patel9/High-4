import json
import sys
from datetime import date, timedelta
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from m5_feature_sql import FEATURE_GROUPS, build_feature_table, feature_names
from split_m5_data import DEVELOPMENT_FILES, FORECAST_LEAD, MANIFEST, VALIDATION_DAYS


EARLIER_FOLDS = (date(2015, 4, 4), date(2015, 8, 8))
TRAIN_STRIDE = 6
WAPE_TOLERANCE = 0.001
FOLD_TOLERANCE = 0.0025
CATEGORICAL = ("item_id", "store_id", "day_of_week", "month")
MODEL_PARAMS = {
    "objective": "regression_l1",
    "num_leaves": 31,
    "learning_rate": 0.08,
    "min_data_in_leaf": 120,
    "verbosity": -1,
    "num_threads": 6,
    "deterministic": True,
    "force_col_wise": True,
    "seed": 42,
}
BOOSTING_ROUNDS = 140


def fold_data(db, validation_start, test_start):
    train_end = validation_start - timedelta(days=FORECAST_LEAD)
    validation_end = validation_start + timedelta(days=VALIDATION_DAYS - 1)
    if validation_end >= test_start:
        raise ValueError("Validation must finish before the final holdout")

    train = db.sql("""
        SELECT * EXCLUDE (series_id, date)
        FROM features
        WHERE date <= ?
          AND md5_number_lower(series_id || date::VARCHAR) % ? = 0
        ORDER BY series_id, date
    """, params=[train_end, TRAIN_STRIDE]).df()
    validation = db.sql("""
        SELECT * EXCLUDE (series_id, date)
        FROM features
        WHERE date BETWEEN ? AND ?
          AND series_id IN (
              SELECT DISTINCT series_id FROM features WHERE date <= ?
          )
        ORDER BY series_id, date
    """, params=[validation_start, validation_end, train_end]).df()

    for column in CATEGORICAL:
        categories = pd.CategoricalDtype(categories=train[column].dropna().unique())
        train[column] = train[column].astype(categories)
        validation[column] = validation[column].astype(categories)

    return train, validation, {
        "train_through": train_end.isoformat(),
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "sampled_train_rows": len(train),
        "validation_rows": len(validation),
    }


def evaluate(db, variants, validation_starts, test_start, include_baselines=False):
    results = {name: [] for name in variants}
    if include_baselines:
        results.update({"sales_lag_14d": [], "sales_mean_28d": []})
    folds = []
    for validation_start in validation_starts:
        train, validation, fold = fold_data(db, validation_start, test_start)
        folds.append(fold)
        print(f"Validation from {validation_start} using {len(train):,} training rows", file=sys.stderr)
        actual = validation["units_sold"].to_numpy()
        total = int(actual.sum())

        def record(name, predictions):
            error = float(np.abs(actual - np.maximum(predictions, 0)).sum())
            results[name].append({"absolute_error": error, "actual_units": total, "wape": error / total})
            print(f"  {name}: {error / total:.4%}", file=sys.stderr)

        if include_baselines:
            for name in ("sales_lag_14d", "sales_mean_28d"):
                record(name, validation[name].fillna(0).to_numpy())

        for name, groups in variants.items():
            columns = feature_names(groups)
            dataset = lgb.Dataset(
                train[columns],
                label=train["units_sold"],
                categorical_feature=[column for column in CATEGORICAL if column in columns],
            )
            model = lgb.train(MODEL_PARAMS, dataset, num_boost_round=BOOSTING_ROUNDS)
            record(name, model.predict(validation[columns], num_threads=MODEL_PARAMS["num_threads"]))
    return results, folds


def pooled_wape(scores):
    return sum(score["absolute_error"] for score in scores) / sum(score["actual_units"] for score in scores)


def close_to(scores, reference):
    return (
        pooled_wape(scores) <= pooled_wape(reference) + WAPE_TOLERANCE
        and all(score["wape"] <= ref["wape"] + FOLD_TOLERANCE for score, ref in zip(scores, reference))
    )


def main():
    manifest = json.loads(MANIFEST.read_text())
    test_start = date.fromisoformat(manifest["holdout"]["start_date"])
    validation_start = date.fromisoformat(manifest["development"]["validation"]["start_date"])
    validation_starts = (*EARLIER_FOLDS, validation_start)
    groups = tuple(FEATURE_GROUPS)
    variants = {"all_features": groups}
    variants.update({f"without_{group}": tuple(other for other in groups if other != group) for group in groups})

    with TemporaryDirectory(prefix="m5-feature-selection-") as temp_dir, duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "temp_directory": temp_dir}
    ) as db:
        db.read_parquet(DEVELOPMENT_FILES).filter(f"date < DATE '{test_start}'").project(
            "series_id, item_id, store_id, date, units_sold, snap_CA"
        ).create_view("development")
        print("Building development features", file=sys.stderr)
        build_feature_table(db)
        results, folds = evaluate(db, variants, validation_starts, test_start, include_baselines=True)

        removable = [
            group for group in groups if close_to(results[f"without_{group}"], results["all_features"])
        ]
        combined = tuple(group for group in groups if group not in removable)
        if len(removable) > 1 and combined:
            variants["combined_reduction"] = combined
            reduced_results, _ = evaluate(db, {"combined_reduction": combined}, validation_starts, test_start)
            results.update(reduced_results)

    best = min(variants, key=lambda name: pooled_wape(results[name]))
    competitive = [name for name in variants if close_to(results[name], results[best])]
    selected = min(
        competitive,
        key=lambda name: (len(feature_names(variants[name])), pooled_wape(results[name])),
    )
    report = {
        "test_start_excluded": test_start.isoformat(),
        "forecast_lead_days": FORECAST_LEAD,
        "train_sample_stride": TRAIN_STRIDE,
        "folds": folds,
        "parameters": MODEL_PARAMS,
        "boosting_rounds": BOOSTING_ROUNDS,
        "wape_tolerance": WAPE_TOLERANCE,
        "fold_wape_tolerance": FOLD_TOLERANCE,
        "feature_groups": {group: list(columns) for group, columns in FEATURE_GROUPS.items()},
        "selected_variant": selected,
        "selected_groups": variants[selected],
        "selected_features": feature_names(variants[selected]),
        "results": {
            name: {"pooled_wape": pooled_wape(scores), "folds": scores}
            for name, scores in results.items()
        },
        "versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
