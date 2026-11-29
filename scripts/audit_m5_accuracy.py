"""Reproduce reference predictions and diagnose WAPE and stocking cost on development only."""

import argparse
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson

from build_m5_features import EXTRA_FEATURES, GROUPS
from m5_feature_sql import build_feature_table
from m5_stocking_policies import integer_policy_candidates, select_integer_policy
from m5_metrics import point_metrics, stocking_metrics, stock_quantity
from prepare_m5_development import EXPERIMENT_SPLIT_DIR
from select_m5_features import EARLIER_FOLDS
from train_m5_models import (PROJECT, FROZEN_FEATURES, fit_model, load_fold, predict,
                             baseline_predictions, matches_feature_digest, load_saved_model)

START = date(2015, 11, 28)
END = date(2016, 1, 8)


def independent_metrics(actual, forecast):
    # Explicit Python sums provide an independent implementation on the scored rows.
    absolute = math.fsum(abs(float(a) - float(p)) for a, p in zip(actual, forecast, strict=True))
    units = math.fsum(map(float, actual))
    short = math.fsum(max(float(a) - float(p), 0) for a, p in zip(actual, forecast, strict=True))
    excess = math.fsum(max(float(p) - float(a), 0) for a, p in zip(actual, forecast, strict=True))
    return {"wape": absolute / units, "absolute_error": absolute, "actual_units": units,
            "mae": absolute / len(actual), "short_units": short, "excess_units": excess,
            "nsc": (2 * short + excess) / units,
            "bias_ratio": (math.fsum(map(float, forecast)) - units) / units}


def granularity(frame, forecast):
    scored = frame[["series_id", "date", "units_sold"]].copy()
    scored["store"] = scored.series_id.str.extract(r"(CA_[1-4])$", expand=False)
    scored["forecast"] = forecast
    result = {"sku_store_day": independent_metrics(scored.units_sold, scored.forecast)["wape"]}
    for name, keys in (("store_day", ["store", "date"]), ("all_stores_day", ["date"]),
                       ("series_entire_window", ["series_id"])):
        totals = scored.groupby(keys, observed=True)[["units_sold", "forecast"]].sum()
        result[name] = independent_metrics(totals.units_sold, totals.forecast)["wape"]
    return result


def policy_candidates(forecast):
    candidates = integer_policy_candidates(forecast)
    return {"continuous": forecast, "floor": candidates.pop("point_floor"),
            "nearest": candidates.pop("point_nearest"),
            "ceiling": candidates.pop("point_ceiling"), **candidates}


def choose_integer_policy(actual, forecasts):
    scored = {name: stocking_metrics(actual, quantity) for name, quantity in policy_candidates(forecasts).items()
              if name != "continuous"}
    return min(scored, key=lambda name: (scored[name]["cost"], name)), scored


def demand_buckets(actual, forecast):
    rows = []
    for label, lower, upper in (("zero", 0, 0), ("one", 1, 1), ("two_to_four", 2, 4),
                                ("five_to_nine", 5, 9), ("ten_plus", 10, np.inf)):
        mask = (actual >= lower) & (actual <= upper)
        error = float(np.abs(actual[mask] - forecast[mask]).sum())
        rows.append({"bucket": label, "rows": int(mask.sum()), "units": float(actual[mask].sum()),
                     "absolute_error": error, "share_of_error": error / np.abs(actual - forecast).sum(),
                     "short_units": float(np.maximum(actual[mask] - forecast[mask], 0).sum()),
                     "excess_units": float(np.maximum(forecast[mask] - actual[mask], 0).sum())})
    return rows


def report_identity_audit():
    files = ["models/m5_phase7/validation_report.json", "reports/m5_forest_tuning.json",
             "reports/m5_shared_history_tuning.json", "reports/m5_ensemble_round1.json",
             "reports/m5_ensemble_round2.json", "reports/m5_ensemble_round3.json",
             "reports/m5_ensemble_round1_seasonal_rescore.json", "reports/m5_algorithm_benchmark.json"]
    mismatches = []

    def inspect(value, location):
        if isinstance(value, dict):
            units = value.get("actual_units", 0)
            if units and {"absolute_error", "wape"} <= value.keys():
                if not math.isclose(value["wape"], value["absolute_error"] / units, rel_tol=1e-8):
                    mismatches.append(location + " WAPE")
            if units and {"understock_units", "overstock_units", "nsc"} <= value.keys():
                expected = (2 * value["understock_units"] + value["overstock_units"]) / units
                if not math.isclose(value["nsc"], expected, rel_tol=1e-8):
                    mismatches.append(location + " NSC")
            for key, child in value.items():
                inspect(child, location + "." + key)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, location + "." + str(index))

    for name in files:
        inspect(json.loads((PROJECT / name).read_text(encoding="utf-8")), name)
    if mismatches:
        raise ValueError(f"Committed metric identities failed: {mismatches}")
    return {"files": files, "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=EXPERIMENT_SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibrate-quantile", action="store_true",
                        help="Fit earlier quantile models to select their rounding on development")
    parser.add_argument("--refit-earlier-origins", action="store_true",
                        help="Refit the existing reference at the two earlier development origins for cost calibration")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frozen_bytes = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(frozen_bytes)
    reference_dir = PROJECT / "models/m5_phase7"
    reference = json.loads((reference_dir / "validation_report.json").read_text())
    if not matches_feature_digest(frozen_bytes, reference["frozen_predictors_sha256"]):
        raise ValueError("Reference and feature provenance differ")
    if (reference["stocking_cost"]["underage_cost"], reference["stocking_cost"]["overage_cost"]) != (2, 1):
        raise ValueError("This audit uses the project cost scenario of shortage 2 and excess 1")
    columns = frozen["selected_features"]
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB",
                               "temp_directory": str(args.output_dir / "spill")}) as db:
        db.read_parquet([str(args.split_dir / "development" / (p + ".parquet"))
                         for p in ("train", "validation")]).create_view("development")
        invalid = db.sql("""SELECT count(*) FROM development WHERE date IS NULL OR date >= DATE '2016-01-09'
            OR units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold < 0
            OR units_sold != trunc(units_sold)""").fetchall()[0][0]
        duplicates = db.sql("SELECT count(*) - count(DISTINCT (series_id, date)) FROM development").fetchall()[0][0]
        if invalid or duplicates:
            raise ValueError("Invalid or contaminated development input")
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        db.execute("CREATE TEMP VIEW development_features AS SELECT *, date - 14 AS forecast_cutoff FROM features")
        train, valid, _, meta = load_fold(db, columns, frozen["selected_categorical_features"], START, END)
        del train
        model = load_saved_model(reference_dir / "point_model.txt")
        quantile = load_saved_model(reference_dir / "quantile_model.txt")
        if model.feature_name() != columns:
            raise ValueError("Model predictor order differs from frozen feature list")
        point = predict(model, valid, columns, reference["point_configuration"]["rounds"])
        quantile_raw = predict(quantile, valid, columns, reference["point_configuration"]["rounds"])
        q_quantile = stock_quantity(quantile_raw)
        actual = valid.units_sold.to_numpy(dtype=np.float64)
        independent = independent_metrics(actual, point)
        expected = reference["latest_development_validation"]["forecast_comparison"]["lightgbm"]
        if len(valid) != 138054 or int(actual.sum()) != expected["actual_units"] or not math.isclose(
                independent["absolute_error"], expected["absolute_error"], rel_tol=1e-9):
            raise ValueError("Reproduced predictions do not match the committed reference report")
        numerator = ", ".join(
            f"count(*) FILTER (WHERE f.sales_lag_{lag}d IS DISTINCT FROM h{lag}.units_sold::FLOAT)"
            for lag in (14, 28, 364))
        joins = " ".join(
            f"LEFT JOIN development h{lag} ON h{lag}.series_id=f.series_id AND h{lag}.date=f.date-{lag}"
            for lag in (14, 28, 364))
        lag_mismatches = db.sql(f"SELECT {numerator} FROM features f {joins} WHERE f.date BETWEEN ? AND ?",
                                params=[START, END]).fetchall()[0]
        if any(lag_mismatches):
            raise ValueError("Date-aligned lag audit failed")
        # Independently aggregate the complete 28-day history for the latest block.
        rolling = db.sql("""WITH checked AS (
            SELECT f.series_id, f.date, any_value(f.sales_mean_28d) AS stored, avg(h.units_sold) AS expected
            FROM features f LEFT JOIN development h ON h.series_id=f.series_id
                AND h.date BETWEEN f.date-41 AND f.date-14
            WHERE f.date BETWEEN ? AND ? GROUP BY f.series_id, f.date)
            SELECT count(*) FILTER (WHERE (stored IS NULL) != (expected IS NULL)
                OR abs(stored-expected) > greatest(1e-5, abs(expected)*1e-6)),
                max(abs(stored-expected)) FROM checked""", params=[START, END]).fetchall()[0]
        if rolling[0]:
            raise ValueError("Rolling window audit failed")
        baselines = baseline_predictions(valid)
        predictions = valid[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        predictions["y_hat"] = point
        predictions["q_quantile"] = q_quantile
        db.from_df(predictions).write_parquet(str(args.output_dir / "reference_predictions.parquet"), compression="zstd")
        latest_policies = {
            **policy_candidates(point),
            "saved_quantile": q_quantile,
            "quantile_continuous": quantile_raw,
            "quantile_floor": np.floor(quantile_raw),
            "quantile_nearest": np.floor(quantile_raw + 0.5),
            "saved_margin": stock_quantity(point, reference["policy_tuning"]["selected_margin"]),
        }
        policy_scores = {name: stocking_metrics(actual, quantity) for name, quantity in latest_policies.items()}
        report = {
            "evaluation": "development", "holdout_read": False, "window": meta,
            "reference_configuration": reference["point_configuration"],
            "stocking_cost": {"underage_cost": 2.0, "overage_cost": 1.0,
                             "normalizer": "total observed units sold"},
            "source_sha256_lf": {str(path.relative_to(PROJECT)): hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for path in (FROZEN_FEATURES, reference_dir / "point_model.txt", reference_dir / "quantile_model.txt")},
            "committed_report_identity_audit": report_identity_audit(),
            "reproduction": {"reported_wape": expected["wape"], "independent": independent,
                             "lag_mismatches_14_28_364": list(lag_mismatches),
                             "rolling_28d_mismatches": rolling[0], "max_rolling_roundoff": rolling[1]},
            "target": {"rows": len(actual), "mean": float(actual.mean()),
                       "median": float(np.median(actual)), "zero_fraction": float((actual == 0).mean()),
                       "std": float(actual.std()), "ten_percent_wape_required_mae": float(actual.mean()*0.1)},
            "baseline_scores": {name: independent_metrics(actual, values) for name, values in baselines.items()},
            "granularity": {"reference": granularity(valid, point),
                            **{name: granularity(valid, values) for name, values in baselines.items()}},
            "target_buckets": demand_buckets(actual, point),
            "latest_policy_scores": policy_scores,
            "latest_grid_best_diagnostic_only": min(policy_scores, key=lambda name: policy_scores[name]["cost"]),
            "poisson_known_mean_illustration": [
                {"lambda": mean, "optimal_median": float(poisson.ppf(0.5, mean)),
                 "expected_wape": float(sum(abs(k-poisson.ppf(0.5, mean))*poisson.pmf(k, mean)
                                           for k in range(100))/mean)}
                for mean in (0.5, 1, 2, 5, 10, 25, 100)],
            "limits": ["No empirical irreducible-error bound is established.",
                       "Poisson values are illustrations under a distributional assumption.",
                       "Post-hoc latest-block grid minima are diagnostic and cannot select a final policy."],
        }
        # For a larger Poisson mean, include its full effective tail.
        report["poisson_known_mean_illustration"][-1]["expected_wape"] = float(sum(
            abs(k-100)*poisson.pmf(k, 100) for k in range(300))/100)
        (args.output_dir / "reference_audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(f"Reference independently reproduced: WAPE {independent['wape']:.4%}", flush=True)
        if args.refit_earlier_origins or args.calibrate_quantile:
            earlier_actual, earlier_forecasts, earlier_quantiles, folds = [], [], [], []
            for start in EARLIER_FOLDS:
                last = start + timedelta(days=41)
                fitting, evaluation, _, fold = load_fold(db, columns, frozen["selected_categorical_features"], start, last)
                parameters = reference["point_configuration"]["parameters"]
                rounds = reference["point_configuration"]["rounds"]
                fold_actual = evaluation.units_sold.to_numpy(dtype=float)
                earlier_actual.append(fold_actual)
                if args.refit_earlier_origins:
                    fitted = fit_model(fitting, columns, frozen["selected_categorical_features"], parameters, {}, rounds)
                    forecast = predict(fitted, evaluation, columns, rounds)
                    earlier_forecasts.append(forecast)
                    fold.update(point_metrics(fold_actual, forecast))
                    print(f"Reproduced earlier reference {start}: WAPE {fold['wape']:.4%}", flush=True)
                    del fitted
                if args.calibrate_quantile:
                    quantile_fit = fit_model(fitting, columns, frozen["selected_categorical_features"],
                                             parameters, {}, rounds, alpha=2/3)
                    earlier_quantiles.append(predict(quantile_fit, evaluation, columns, rounds))
                    print(f"Fitted earlier quantile {start}", flush=True)
                    del quantile_fit
                folds.append(fold)
                del fitting, evaluation
            calibration_actual = np.concatenate(earlier_actual)
            if args.refit_earlier_origins:
                chosen, grid = choose_integer_policy(calibration_actual, np.concatenate(earlier_forecasts))
                report["earlier_calibrated_policy"] = {
                    "folds": folds, "chosen": chosen, "earlier_scores": grid,
                    "latest_score": policy_scores[chosen],
                    "continuous_reference_latest": policy_scores["continuous"],
                    "quantity_rule": "chosen on earlier folds; applied unchanged to latest",
                }
            if args.calibrate_quantile:
                values = np.concatenate(earlier_quantiles)
                quantities = {rounding: stock_quantity(values, rounding=rounding)
                              for rounding in ("floor", "nearest", "ceiling")}
                chosen, scores = select_integer_policy(calibration_actual, quantities)
                report["earlier_calibrated_quantile_rounding"] = {
                    "folds": folds, "selected_rounding": chosen, "earlier_scores": scores,
                    "latest_score": stocking_metrics(actual, stock_quantity(quantile_raw, rounding=chosen)),
                }
        (args.output_dir / "accuracy_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(json.dumps({"reference_wape":independent["wape"], "granularity":report["granularity"],
                          "target":report["target"],
                          "best_latest_cost_diagnostic":report["latest_grid_best_diagnostic_only"]},indent=2))


if __name__ == "__main__":
    main()
