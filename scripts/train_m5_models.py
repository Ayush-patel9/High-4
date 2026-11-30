import argparse
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from build_m5_features import OUTPUT as FEATURE_DIR, SCALED_FEATURES
from select_m5_features import EARLIER_FOLDS
from m5_stocking_policies import integer_policy_candidates, select_integer_policy
from m5_metrics import (DEFAULT_UNDERAGE_COST, DEFAULT_OVERAGE_COST, point_metrics,
                        stocking_metrics, stock_quantity)
from split_m5_data import DATA_DIR, FORECAST_LEAD, VALIDATION_DAYS


PROJECT = DATA_DIR.parent
FROZEN_FEATURES = PROJECT / "reports" / "m5_final_feature_selection.json"
OUTPUT = PROJECT / "models" / "m5_phase7"
ROUND_GRID = (80, 140, 220)
CONFIG_GRID = {
    "reference": {},
    "more_leaves": {"num_leaves": 63, "min_data_in_leaf": 200},
    "recent_history": {"weight_half_life_days": 540},
}
MARGINS = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5)
BASELINES = ("seasonal_naive", "moving_average", "series_average")
FITTED_PREDICTORS = {
    "item_code", "store_code", "item_target_mean", "store_target_mean",
    *(f"{name}_scaled" for name in SCALED_FEATURES),
}


def feature_digest(content):
    """Canonicalize Git's Windows text line endings for cross-platform provenance."""
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def matches_feature_digest(content, expected):
    # Accept legacy reports that recorded raw bytes before canonicalization.
    return expected in (feature_digest(content), hashlib.sha256(content).hexdigest())


def load_saved_model(path):
    # LightGBM tree-size offsets assume LF. Universal-newline reading repairs CRLF checkouts.
    return lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))


def load_fold(db, columns, categorical, start, end):
    cutoff = start - timedelta(days=FORECAST_LEAD)
    predictors = ", ".join(f'"{name}"' for name in columns)
    train = db.sql(f"""
        SELECT date, units_sold, {predictors}
        FROM development_features
        WHERE date <= ?
        ORDER BY series_id, date
    """, params=[cutoff]).df()
    validation = db.sql(f"""
        WITH series_means AS (
            SELECT series_id, avg(units_sold) AS series_average
            FROM development_features
            WHERE date <= ?
            GROUP BY series_id
        )
        SELECT series_id, date, forecast_cutoff, units_sold, series_average, {predictors}
        FROM development_features JOIN series_means USING (series_id)
        WHERE date BETWEEN ? AND ?
        ORDER BY series_id, date
    """, params=[cutoff, start, end]).df()
    if (
        train.empty or validation.empty
        or train["date"].max().date() > cutoff
        or (validation["date"] - validation["forecast_cutoff"]).dt.days.ne(FORECAST_LEAD).any()
    ):
        raise ValueError(f"Unexpected data or forecast cutoff for validation starting {start}")

    categories = {}
    for column in categorical:
        values = sorted(train[column].dropna().unique().tolist())
        dtype = pd.CategoricalDtype(categories=values)
        train[column] = train[column].astype(dtype)
        validation[column] = validation[column].astype(dtype)
        categories[column] = values
    return train, validation, categories, {
        "validation_start": start.isoformat(), "validation_end": end.isoformat(),
        "fit_through": cutoff.isoformat(), "train_rows": len(train), "validation_rows": len(validation),
    }


def fit_model(train, columns, categorical, parameters, changes, rounds, *, alpha=None):
    parameters = {**parameters, **changes}
    half_life = parameters.pop("weight_half_life_days", None)
    weights = None
    if half_life is not None:
        days_old = (train["date"].max() - train["date"]).dt.days.to_numpy()
        weights = np.exp2(-days_old / half_life)
    if alpha is not None:
        parameters.update(objective="quantile", alpha=alpha)
    dataset = lgb.Dataset(
        train[columns], label=train["units_sold"], categorical_feature=categorical, weight=weights
    )
    return lgb.train(parameters, dataset, num_boost_round=rounds)


def predict(model, validation, columns, rounds):
    return np.maximum(model.predict(validation[columns], num_iteration=rounds, num_threads=6), 0)


def baseline_predictions(validation):
    series_average = validation["series_average"]
    return {
        "seasonal_naive": validation["sales_lag_14d"].fillna(series_average).to_numpy(),
        "moving_average": validation["sales_mean_28d"].fillna(series_average).to_numpy(),
        "series_average": series_average.to_numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description="Tune and train direct M5 models on development data.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--underage-cost", type=float, default=DEFAULT_UNDERAGE_COST)
    parser.add_argument("--overage-cost", type=float, default=DEFAULT_OVERAGE_COST)
    args = parser.parse_args()
    costs = (args.underage_cost, args.overage_cost)
    if not all(math.isfinite(cost) and cost > 0 for cost in costs) or not math.isfinite(sum(costs)):
        parser.error("Stocking costs must be positive, finite numbers with a finite sum")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    feature_bytes = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(feature_bytes)
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text())
    columns = frozen["selected_features"]
    categorical = frozen["selected_categorical_features"]
    approved = set(manifest["selected_predictors"]) | set(manifest["additional_predictor_candidates"])
    if (
        not frozen["frozen"] or frozen["forecast_lead_days"] != FORECAST_LEAD
        or len(set(columns)) != len(columns) or set(columns) - approved
        or set(columns) & set(manifest["keys_and_target"]) or set(categorical) - set(columns)
    ):
        raise ValueError("Expected the frozen, audited Phase 6 predictor list")
    if set(columns) & FITTED_PREDICTORS:
        raise ValueError("Fitted predictors require a separate preprocessing snapshot for each rolling origin")
    parameters = frozen["model_parameters"]
    alpha = costs[0] / sum(costs)
    validation_spec = manifest["partitions"]["validation"]
    comparison_start = date.fromisoformat(validation_spec["start_date"])
    comparison_end = date.fromisoformat(validation_spec["end_date"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m5-models-", dir=output.parent) as temp_dir, duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "temp_directory": str(Path(temp_dir) / "spill")}
    ) as db:
        staged = Path(temp_dir) / "phase7"
        staged.mkdir()
        db.read_parquet([str(FEATURE_DIR / f"{role}.parquet") for role in ("train", "validation")]).create_view(
            "development_features"
        )
        tuning_folds = []
        tuning_scores = {}
        for start in EARLIER_FOLDS:
            end = start + timedelta(days=VALIDATION_DAYS - 1)
            if end >= comparison_start:
                raise ValueError("Hyperparameter tuning must finish before the comparison block")
            train, validation, _, fold = load_fold(db, columns, categorical, start, end)
            actual = validation["units_sold"].to_numpy()
            predictions = {}
            print(f"Tuning on {start} through {end}, fitting through {fold['fit_through']}", flush=True)
            for name, changes in CONFIG_GRID.items():
                model = fit_model(train, columns, categorical, parameters, changes, max(ROUND_GRID))
                for rounds in ROUND_GRID:
                    key = (name, rounds)
                    predicted = predict(model, validation, columns, rounds)
                    predictions[key] = predicted
                    tuning_scores.setdefault(key, []).append(point_metrics(actual, predicted))
                print(f"  {name}: " + ", ".join(
                    f"{rounds} rounds {tuning_scores[(name, rounds)][-1]['wape']:.2%}" for rounds in ROUND_GRID
                ), flush=True)
            tuning_folds.append((fold, actual, predictions))
            del train, validation

        pooled_scores = {
            key: sum(fold["absolute_error"] for fold in folds) / sum(fold["actual_units"] for fold in folds)
            for key, folds in tuning_scores.items()
        }
        configuration, rounds = min(pooled_scores, key=lambda key: (pooled_scores[key], key[1], key[0]))
        changes = CONFIG_GRID[configuration]
        tuning_actual = np.concatenate([actual for _, actual, _ in tuning_folds])
        tuning_point = np.concatenate([predictions[(configuration, rounds)] for _, _, predictions in tuning_folds])
        print(f"Selected {configuration} at {rounds} rounds. Calibrating stock policies.", flush=True)

        margins = {
            margin: stocking_metrics(tuning_actual, stock_quantity(tuning_point, margin), *costs)
            for margin in MARGINS
        }
        margin = min(margins, key=lambda value: (margins[value]["nsc"], value))
        quantile_trials = []
        raw_quantile_trials = []
        for fold, _, _ in tuning_folds:
            start = date.fromisoformat(fold["validation_start"])
            end = date.fromisoformat(fold["validation_end"])
            train, validation, _, _ = load_fold(db, columns, categorical, start, end)
            model = fit_model(train, columns, categorical, parameters, changes, rounds, alpha=alpha)
            raw_quantile = predict(model, validation, columns, rounds)
            raw_quantile_trials.append(raw_quantile)
            quantile_trials.append(stock_quantity(raw_quantile))
            del train, validation
        tuning_stocking = {
            "q_equal_y_hat": stocking_metrics(tuning_actual, tuning_point, *costs),
            "safety_margin": margins[margin],
            "quantile": stocking_metrics(tuning_actual, np.concatenate(quantile_trials), *costs),
        }
        integer_tuning = integer_policy_candidates(tuning_point, np.concatenate(raw_quantile_trials), margin)
        chosen_policy, integer_tuning_scores = select_integer_policy(tuning_actual, integer_tuning, *costs)
        for (fold, fold_actual, predictions), quantile_quantity, raw_quantity in zip(
            tuning_folds, quantile_trials, raw_quantile_trials, strict=True
        ):
            fold_point = predictions[(configuration, rounds)]
            fold["selected_operational_policy"] = stocking_metrics(
                fold_actual, integer_policy_candidates(fold_point, raw_quantity, margin)[chosen_policy], *costs)
            fold["policy_comparison"] = {
                "q_equal_y_hat": stocking_metrics(fold_actual, fold_point, *costs),
                "safety_margin": stocking_metrics(fold_actual, stock_quantity(fold_point, margin), *costs),
                "quantile": stocking_metrics(fold_actual, quantile_quantity, *costs),
            }

        print("Fitting point and quantile models for the latest validation block", flush=True)
        train, validation, categories, comparison = load_fold(
            db, columns, categorical, comparison_start, comparison_end
        )
        if (
            comparison["validation_rows"] != validation_spec["rows"]
            or comparison["fit_through"] != manifest["preprocessing_fit_through"]
            or comparison["train_rows"] != manifest["partitions"]["train"]["rows"]
        ):
            raise ValueError("Latest validation coverage differs from the Phase 5 manifest")
        point_model = fit_model(train, columns, categorical, parameters, changes, rounds)
        quantile_model = fit_model(train, columns, categorical, parameters, changes, rounds, alpha=alpha)
        actual = validation["units_sold"].to_numpy()
        point = predict(point_model, validation, columns, rounds)
        quantile = predict(quantile_model, validation, columns, rounds)
        forecasts = {**baseline_predictions(validation), "lightgbm": point}
        operational_quantities = integer_policy_candidates(point, quantile, margin)
        quantities = {"q_equal_y_hat": point, "safety_margin": stock_quantity(point, margin),
                      "quantile": stock_quantity(quantile), **operational_quantities}
        comparisons = {
            name: {**point_metrics(actual, forecast), "q_equal_y_hat": stocking_metrics(actual, forecast, *costs)}
            for name, forecast in forecasts.items()
        }
        policies = {name: stocking_metrics(actual, quantities[name], *costs)
                    for name in ("q_equal_y_hat", "safety_margin", "quantile")}
        operational_scores = {name: stocking_metrics(actual, quantity, *costs)
                              for name, quantity in operational_quantities.items()}

        point_model.save_model(str(staged / "point_model.txt"))
        quantile_model.save_model(str(staged / "quantile_model.txt"))
        predictions = validation[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        predictions["y_hat"] = point
        for name in BASELINES:
            predictions[f"y_hat_{name}"] = forecasts[name]
        predictions["q_equal_y_hat"] = point
        predictions["q_safety_margin"] = quantities["safety_margin"].astype(np.int64)
        predictions["q_quantile"] = quantities["quantile"].astype(np.int64)
        predictions["q_selected"] = quantities[chosen_policy]
        db.from_df(predictions).write_parquet(str(staged / "validation_predictions.parquet"), compression="zstd")

        report = {
            "forecast_lead_days": FORECAST_LEAD,
            "strategy": "One global direct 14-day model with an as-of feature row for each forecast date.",
            "frozen_predictors_sha256": feature_digest(feature_bytes),
            "predictors": columns,
            "categorical_values": categories,
            "tuning_folds": [fold for fold, _, _ in tuning_folds],
            "hyperparameter_trials": [
                {"configuration": name, "changes": CONFIG_GRID[name], "rounds": count,
                 "pooled_wape": pooled_scores[(name, count)], "folds": scores}
                for (name, count), scores in tuning_scores.items()
            ],
            "point_configuration": {"name": configuration, "parameters": {**parameters, **changes}, "rounds": rounds},
            "stocking_cost": {
                "status": "Project convention: linear shortage/excess cost normalized by observed sales.",
                "underage_cost": costs[0], "overage_cost": costs[1],
                "normalizer": "total observed units sold",
                "formula": "(underage_cost * total short units + overage_cost * total excess units) / total observed units sold",
            },
            "policy_tuning": {
                "margin_candidates": [{"margin": value, **metrics} for value, metrics in margins.items()],
                "selected_margin": margin, "quantile_alpha": alpha, "quantity_rounding": "floor, nearest and ceiling compared on earlier folds; q_equal_y_hat stays continuous",
                "policy": chosen_policy, "pooled_costs": tuning_stocking,
                "integer_policy_trials": integer_tuning_scores,
            },
            "latest_development_validation": {
                **comparison, "forecast_comparison": comparisons, "policy_comparison": policies,
                "operational_policy_comparison": operational_scores,
                "selected_operational_policy": operational_scores[chosen_policy],
            },
            "library_versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__},
        }
        (staged / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(output)

    print(f"Saved validation models, predictions, and scores in {output}")


if __name__ == "__main__":
    main()
