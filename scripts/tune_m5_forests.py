"""Compare conservative tree ensembles on the existing M5 development features."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from select_m5_features import EARLIER_FOLDS
from split_m5_data import FORECAST_LEAD, VALIDATION_DAYS
from train_m5_models import (
    FEATURE_DIR, FITTED_PREDICTORS, FROZEN_FEATURES, OUTPUT, PROJECT,
    fit_model, load_fold, matches_feature_digest, point_metrics, predict, stocking_metrics,
)


HOLDOUT_START = date(2016, 1, 9)
FOLDS = (*EARLIER_FOLDS, date(2015, 10, 3))
SEED = 42
THREADS = 6
FOREST_ROWS = 250_000
GATE = 0.0025
BOOST_ROUNDS = (110, 220)
WEEKDAY_LAGS = [f"sales_lag_{days}d" for days in (14, 21, 28, 42, 56)]
SEASONAL_FEATURES = ["weekday_mean", "weekday_median", "weekday_count"]
FORESTS = {
    "random_forest": (RandomForestRegressor, False, 12, 180, 40),
    "random_forest_log": (RandomForestRegressor, True, 14, 140, 40),
    "extra_trees_log": (ExtraTreesRegressor, True, 16, 100, 56),
}
BLENDS = {"blend_forest_15": 0.15, "blend_forest_30": 0.30}
DEFAULT_REPORT = PROJECT / "reports" / "m5_forest_tuning.json"


def load_project():
    feature_bytes = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(feature_bytes)
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text())
    reference = json.loads((OUTPUT / "validation_report.json").read_text())
    columns = frozen["selected_features"]
    categories = frozen["selected_categorical_features"]
    allowed = set(manifest["selected_predictors"]) | set(manifest["additional_predictor_candidates"])
    if (
        not frozen["frozen"] or frozen["forecast_lead_days"] != FORECAST_LEAD
        or (set(columns) - allowed)
        or set(columns) & (FITTED_PREDICTORS | set(manifest["keys_and_target"]))
        or set(categories) - set(columns)
        or not matches_feature_digest(feature_bytes, reference["frozen_predictors_sha256"])
    ):
        raise ValueError("Expected the original frozen 14-day predictor list")
    recorded = reference["latest_development_validation"]
    partition = manifest["partitions"]["validation"]
    start = date.fromisoformat(partition["start_date"])
    end = date.fromisoformat(partition["end_date"])
    if not (
        start <= end < HOLDOUT_START
        and all(fold + timedelta(days=VALIDATION_DAYS - 1) < start for fold in FOLDS)
        and (start.isoformat(), end.isoformat(), partition["rows"]) ==
        (recorded["validation_start"], recorded["validation_end"], recorded["validation_rows"])
    ):
        raise ValueError("Unexpected validation windows")
    return columns, categories, manifest, reference, start, end


def check_features(db, path, partition):
    stats = db.sql("""
        SELECT min(date), max(date), count(*), count(*) FILTER (WHERE
            date IS NULL OR forecast_cutoff IS DISTINCT FROM date - INTERVAL 14 DAY
            OR units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold < 0)
        FROM read_parquet(?)
    """, params=[str(path)]).fetchall()[0]
    first, last, rows, invalid = stats
    if (
        not first or not last or last >= HOLDOUT_START or invalid
        or (first.isoformat(), last.isoformat(), rows) !=
        (partition["start_date"], partition["end_date"], partition["rows"])
    ):
        raise ValueError(f"Unexpected development features in {path.name}: {stats}")


def forest_predictions(train, validation, columns, names):
    if not names:
        return {}
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(train), size=min(len(train), FOREST_ROWS), replace=False)
    x = train.iloc[sample][columns].astype("float32").fillna(-1).to_numpy()
    y = train["units_sold"].to_numpy()[sample]
    xv = validation[columns].astype("float32").fillna(-1).to_numpy()
    forecasts = {}
    for name in names:
        estimator, logarithmic, depth, leaf, trees = FORESTS[name]
        bootstrap = estimator is RandomForestRegressor
        model = estimator(
            n_estimators=trees, max_depth=depth, min_samples_leaf=leaf,
            max_features=0.65, bootstrap=bootstrap, max_samples=0.8 if bootstrap else None,
            n_jobs=THREADS, random_state=SEED,
        )
        model.fit(x, np.log1p(y) if logarithmic else y)
        forecast = model.predict(xv)
        forecasts[name] = np.expm1(forecast) if logarithmic else forecast
    return forecasts


def add_seasonal_features(frame):
    lags = frame[WEEKDAY_LAGS]
    frame["weekday_mean"] = lags.mean(axis=1).astype("float32")
    frame["weekday_median"] = lags.median(axis=1).astype("float32")
    frame["weekday_count"] = lags.notna().sum(axis=1).astype("float32")


def seasonal_predictions(train, validation, columns, categories, parameters, rounds):
    if not rounds:
        return {}
    for frame in (train, validation):
        add_seasonal_features(frame)
    expanded = columns + SEASONAL_FEATURES
    regularization = {"num_leaves": 47, "min_data_in_leaf": 400, "lambda_l2": 2.0}
    model = fit_model(train, expanded, categories, parameters, regularization, max(rounds))
    return {f"seasonal_l1_{count}": predict(model, validation, expanded, count) for count in rounds}


def pooled(scores):
    return sum(row["absolute_error"] for row in scores) / sum(row["actual_units"] for row in scores)


def choose_candidates(trials):
    incumbent = trials["lightgbm_reference"]
    challenger = min((name for name in trials if name != "lightgbm_reference"),
                     key=lambda name: (pooled(trials[name]), name))
    forest = min(FORESTS, key=lambda name: (pooled(trials[name]), name))
    eligible = [
        name for name, scores in trials.items()
        if name != "lightgbm_reference" and pooled(incumbent) - pooled(scores) >= GATE
        and all(row["wape"] <= ref["wape"] + GATE for row, ref in zip(scores, incumbent, strict=True))
    ]
    selected = min(eligible, key=lambda name: (pooled(trials[name]), name)) if eligible else "lightgbm_reference"
    return selected, challenger, forest


def reference_predictions(db, validation, reference):
    file = OUTPUT / "validation_predictions.parquet"
    ordered = db.read_parquet(str(file)).project(
        "series_id, date, forecast_cutoff, units_sold, y_hat"
    ).order("series_id, date").df()
    for key in ("series_id", "date", "forecast_cutoff", "units_sold"):
        if len(ordered) != len(validation) or not (ordered[key].to_numpy() == validation[key].to_numpy()).all():
            raise ValueError("Saved LightGBM predictions and validation feature rows differ")
    forecast = ordered["y_hat"].to_numpy()
    expected = reference["latest_development_validation"]["forecast_comparison"]["lightgbm"]["wape"]
    actual = validation["units_sold"].to_numpy()
    if not np.isfinite(forecast).all() or (forecast < 0).any() or not np.isclose(
        point_metrics(actual, forecast)["wape"], expected, rtol=1e-8,
    ):
        raise ValueError("Saved LightGBM forecast differs from its validation report")
    return forecast


def write_json(path, payload):
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(payload, indent=2) + "\n")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    destination = args.report.resolve()
    selection_path = destination.with_name(destination.stem + "_selection.json")
    if destination.exists() or selection_path.exists():
        parser.error("Choose a new report path to preserve existing decisions and scores.")
    columns, categories, manifest, reference, latest_start, latest_end = load_project()
    old_config = reference["point_configuration"]
    parameters = {**old_config["parameters"], "num_threads": THREADS}
    reference_rounds = old_config["rounds"]
    costs = reference["stocking_cost"]
    train_file = FEATURE_DIR / "train.parquet"
    validation_file = FEATURE_DIR / "validation.parquet"

    with TemporaryDirectory(prefix="high-4-tuning-") as work, duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "temp_directory": work},
    ) as db:
        check_features(db, train_file, manifest["partitions"]["train"])
        db.read_parquet(str(train_file)).create_view("development_features")
        trials = {}
        fold_meta = []
        for start in FOLDS:
            end = start + timedelta(days=VALIDATION_DAYS - 1)
            train, validation, _, meta = load_fold(db, columns, categories, start, end)
            fold_meta.append(meta)
            print(f"Tuning {start} to {end}, fit through {meta['fit_through']}", flush=True)
            actual = validation["units_sold"].to_numpy()
            model = fit_model(train, columns, categories, parameters, {}, reference_rounds)
            baseline = predict(model, validation, columns, reference_rounds)
            del model
            forecasts = {"lightgbm_reference": baseline, **forest_predictions(train, validation, columns, FORESTS)}
            for name, weight in BLENDS.items():
                forecasts[name] = (1 - weight) * baseline + weight * forecasts["random_forest_log"]
            forecasts.update(seasonal_predictions(train, validation, columns, categories, parameters, BOOST_ROUNDS))
            for name, forecast in forecasts.items():
                metric = point_metrics(actual, forecast)
                trials.setdefault(name, []).append(metric)
                print(f"  {name:22} {metric['wape']:.4%}", flush=True)
            del train, validation, forecasts

        selected, challenger, forest = choose_candidates(trials)
        frozen = {
            "selection_rule": "Minimize pooled WAPE subject to >=0.25 pp pooled improvement and <=0.25 pp regression on every fold",
            "selection": selected,
            "best_pooled_challenger": challenger,
            "best_standalone_forest": forest,
            "folds": fold_meta,
            "trials": {name: {"pooled_wape": pooled(scores), "fold_scores": scores} for name, scores in trials.items()},
            "forest_training_rows_cap": FOREST_ROWS,
            "seed": SEED,
        }
        write_json(selection_path, frozen)
        print(f"Frozen decision: {selected}; best challenger: {challenger}; best standalone forest: {forest}", flush=True)

        # Attach the latest validation feature file only after persisting the selection.
        check_features(db, validation_file, manifest["partitions"]["validation"])
        db.execute("DROP VIEW development_features")
        db.read_parquet([str(train_file), str(validation_file)]).create_view("development_features")
        train, validation, _, meta = load_fold(db, columns, categories, latest_start, latest_end)
        if meta["fit_through"] != manifest["preprocessing_fit_through"]:
            raise ValueError("Unexpected latest validation fit cutoff")
        actual = validation["units_sold"].to_numpy()
        shortlist = dict.fromkeys(("lightgbm_reference", selected, challenger, forest))
        baseline = reference_predictions(db, validation, reference)
        forests = set(shortlist) & set(FORESTS)
        if set(shortlist) & set(BLENDS):
            forests.add("random_forest_log")
        forecasts = {"lightgbm_reference": baseline, **forest_predictions(train, validation, columns, sorted(forests))}
        for name in set(shortlist) & set(BLENDS):
            weight = BLENDS[name]
            forecasts[name] = (1 - weight) * baseline + weight * forecasts["random_forest_log"]
        rounds = [count for count in BOOST_ROUNDS if f"seasonal_l1_{count}" in shortlist]
        forecasts.update(seasonal_predictions(train, validation, columns, categories, parameters, rounds))
        latest = {}
        for name in shortlist:
            forecast = forecasts[name]
            latest[name] = {
                **point_metrics(actual, forecast),
                "signed_bias_ratio": float((forecast - actual).sum() / actual.sum()),
                "q_equal_y_hat": stocking_metrics(actual, forecast, costs["underage_cost"], costs["overage_cost"]),
            }
            print(f"Latest development {name:22} WAPE {latest[name]['wape']:.4%}; "
                  f"NSC {latest[name]['q_equal_y_hat']['nsc']:.4f}", flush=True)
        write_json(destination, {
            **frozen,
            "latest_development": {**meta, "scores": latest},
            "stocking_cost": {"underage_cost": costs["underage_cost"], "overage_cost": costs["overage_cost"]},
            "forecast_lead_days": FORECAST_LEAD,
            "holdout_read": False,
            "limitations": [
                "Latest development was used in earlier feature work and is not an independent test.",
                "Forest fits use a fixed sample cap; validation scores use every eligible row.",
                "Stocking costs are provisional and use q equal to the forecast.",
            ],
            "versions": {"duckdb": duckdb.__version__, "lightgbm": lightgbm.__version__,
                         "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        })
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
