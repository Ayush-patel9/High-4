"""Weighted multi-model ensemble on M5 development data. Never reads the holdout.

Base learners are fitted per rolling fold with labels through the fold's first
forecast cutoff (t - 14). Blend weights are learned out-of-fold: every earlier
fold is scored with weights fitted on the *other* folds, so the selection score
never sees its own labels. The chosen blend and its final weights (fitted on all
earlier folds) are written to disk before the latest development block is read.
The latest block was used by prior feature work and is NOT an unbiased test.
"""
import argparse
import hashlib
import json
import time
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from m5_ensemble_weights import (
    METHODS as ALL_METHODS, TIER_EDGES, choose_method, fit_blend, leave_one_fold_out, pooled, score,
)
from split_m5_data import FORECAST_LEAD, VALIDATION_DAYS
from train_m5_models import (
    FEATURE_DIR, FITTED_PREDICTORS, FROZEN_FEATURES, OUTPUT, fit_model, load_fold,
    predict, stocking_metrics,
)


HOLDOUT_START = date(2016, 1, 9)
FOLDS = (date(2015, 4, 4), date(2015, 8, 8), date(2015, 10, 3))
THREADS = 12
SEED = 42
FOREST_ROWS = 250_000
REFERENCE = "lgb_l1_reference"
WEEKDAY_LAGS = [f"sales_lag_{days}d" for days in (14, 21, 28, 35, 42, 56)]
DERIVED = ["weekday_lag_mean", "weekday_lag_median", "weekday_lag_count", "mean_7_over_56"]
EXTRA = ["sales_lag_35d", "snap_CA", "is_independence_day"]
IDS = ["item_id", "store_id"]
# Fixed a priori. Diversity (loss, feature view, learner family) matters more
# for an ensemble than squeezing each member, and every extra tuned knob would
# be selected on the same earlier folds as the weights.
LGB_VARIANTS = {
    "lgb_l1_ids": dict(features="expanded", rounds=320, changes={
        "num_leaves": 127, "min_data_in_leaf": 300, "learning_rate": 0.06, "lambda_l2": 2.0,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "cat_smooth": 30.0, "cat_l2": 20.0, "min_data_per_group": 200, "seed": 7}),
    "lgb_tweedie": dict(features="expanded", rounds=400, changes={
        "objective": "tweedie", "tweedie_variance_power": 1.2, "num_leaves": 127,
        "min_data_in_leaf": 300, "learning_rate": 0.05, "lambda_l2": 2.0,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "cat_smooth": 30.0, "cat_l2": 20.0, "min_data_per_group": 200, "seed": 11}),
    "lgb_huber_log": dict(features="expanded", rounds=320, log_target=True, changes={
        "objective": "huber", "alpha": 1.0, "num_leaves": 127, "min_data_in_leaf": 300,
        "learning_rate": 0.06, "lambda_l2": 2.0, "feature_fraction": 0.8,
        "bagging_fraction": 0.8, "bagging_freq": 1, "cat_smooth": 30.0, "cat_l2": 20.0,
        "min_data_per_group": 200, "seed": 13}),
}
XGB_VARIANTS = {
    "xgb_l1": dict(rounds=350, params={
        "objective": "reg:absoluteerror", "max_depth": 9, "eta": 0.08, "min_child_weight": 200,
        "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 2.0, "max_bin": 256}),
    "xgb_tweedie": dict(rounds=400, params={
        "objective": "reg:tweedie", "tweedie_variance_power": 1.2, "max_depth": 8, "eta": 0.06,
        "min_child_weight": 200, "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 2.0,
        "max_bin": 256}),
}
# Round 1 compares the methods available when it was run.
METHODS = tuple(m for m in ALL_METHODS if m != "tiered_holiday_ref")
MEMBERS = (REFERENCE, *LGB_VARIANTS, *XGB_VARIANTS, "rf_log", "weekday_baseline")


def add_derived(frame):
    lags = frame[WEEKDAY_LAGS]
    frame["weekday_lag_mean"] = lags.mean(axis=1).astype("float32")
    frame["weekday_lag_median"] = lags.median(axis=1).astype("float32")
    frame["weekday_lag_count"] = lags.notna().sum(axis=1).astype("float32")
    frame["mean_7_over_56"] = (frame["sales_mean_7d"] / (frame["sales_mean_56d"] + 0.1)).astype("float32")
    for column in ("snap_CA", "is_independence_day"):
        frame[column] = frame[column].astype("float32")


def numeric(frame, columns):
    out = frame[columns].copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].cat.codes.astype("float32").where(out[column].notna())
    return out.astype("float32")


def fit_members(train, valid, original, categorical, parameters, ref_rounds, log):
    expanded = list(dict.fromkeys(original + EXTRA + DERIVED + IDS))
    expanded_cats = list(dict.fromkeys(categorical + IDS))
    for frame in (train, valid):
        add_derived(frame)
    out = {}

    def timed(name, make):
        began = time.time()
        out[name] = np.maximum(np.asarray(make(), dtype=float), 0)
        log(f"    {name:18} {time.time() - began:6.0f}s")

    def reference():
        model = fit_model(train, original, categorical, parameters, {}, ref_rounds)
        return predict(model, valid, original, ref_rounds)
    timed(REFERENCE, reference)

    for name, spec in LGB_VARIANTS.items():
        def run(spec=spec):
            columns = expanded if spec["features"] == "expanded" else original
            cats = [c for c in expanded_cats if c in columns]
            frame = train
            if spec.get("log_target"):
                frame = train[["date", *columns]].assign(units_sold=np.log1p(train["units_sold"]))
            model = fit_model(frame, columns, cats, {**parameters, "num_threads": THREADS},
                              spec["changes"], spec["rounds"])
            raw = model.predict(valid[columns], num_iteration=spec["rounds"], num_threads=THREADS)
            return np.expm1(raw) if spec.get("log_target") else raw
        timed(name, run)

    xgb_columns = [c for c in expanded]
    dtrain = xgb.DMatrix(train[xgb_columns], label=train["units_sold"], enable_categorical=True, nthread=THREADS)
    dvalid = xgb.DMatrix(valid[xgb_columns], enable_categorical=True, nthread=THREADS)
    for name, spec in XGB_VARIANTS.items():
        def run(spec=spec):
            params = {**spec["params"], "tree_method": "hist", "nthread": THREADS, "seed": SEED,
                      "max_cat_to_onehot": 8, "verbosity": 0}
            booster = xgb.train(params, dtrain, num_boost_round=spec["rounds"])
            return booster.predict(dvalid)
        timed(name, run)
    del dtrain, dvalid

    def forest():
        rows = np.random.default_rng(SEED).choice(len(train), size=min(len(train), FOREST_ROWS), replace=False)
        columns = original + EXTRA + DERIVED
        x = numeric(train.iloc[rows], columns).fillna(-1).to_numpy()
        model = RandomForestRegressor(n_estimators=60, max_depth=16, min_samples_leaf=40, max_features=0.6,
                                      max_samples=0.8, n_jobs=THREADS, random_state=SEED)
        model.fit(x, np.log1p(train["units_sold"].to_numpy()[rows]))
        return np.expm1(model.predict(numeric(valid, columns).fillna(-1).to_numpy()))
    timed("rf_log", forest)

    # Interpretable same-weekday median baseline; gives the blend a cheap
    # robust anchor for series where the trees overfit.
    timed("weekday_baseline", lambda: valid["weekday_lag_median"].fillna(valid["sales_mean_28d"])
          .fillna(valid["series_average"]).to_numpy())
    return np.column_stack([out[name] for name in MEMBERS])


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models/m5_ensemble"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")

    # Normalize CRLF so a Windows checkout (core.autocrlf) hashes like the committed file.
    frozen_bytes = FROZEN_FEATURES.read_bytes().replace(b"\r\n", b"\n")
    frozen = json.loads(frozen_bytes)
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text())
    phase7 = json.loads((OUTPUT / "validation_report.json").read_text())
    original = frozen["selected_features"]
    categorical = frozen["selected_categorical_features"]
    if (not frozen["frozen"] or frozen["forecast_lead_days"] != FORECAST_LEAD
            or phase7["frozen_predictors_sha256"] != hashlib.sha256(frozen_bytes).hexdigest()
            or set(original) & FITTED_PREDICTORS):
        raise ValueError("Expected the audited Phase 7 predictor list")
    parts = manifest["partitions"]
    latest_start = date.fromisoformat(parts["validation"]["start_date"])
    latest_end = date.fromisoformat(parts["validation"]["end_date"])
    if not latest_end < HOLDOUT_START or any(f + timedelta(days=VALIDATION_DAYS - 1) >= latest_start for f in FOLDS):
        raise ValueError("Tuning folds, latest block and holdout must be disjoint")
    parameters = {**phase7["point_configuration"]["parameters"], "num_threads": THREADS}
    ref_rounds = phase7["point_configuration"]["rounds"]
    costs = phase7["stocking_cost"]
    columns = list(dict.fromkeys(original + EXTRA + IDS + WEEKDAY_LAGS))
    cats = list(dict.fromkeys(categorical + IDS))

    def log(message):
        print(message, flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".m5-ensemble-") as work, duckdb.connect(
        config={"threads": 4, "memory_limit": "4GB", "temp_directory": str(Path(work) / "spill")}
    ) as db:
        staged = Path(work) / "results"
        staged.mkdir()
        train_file = FEATURE_DIR / "train.parquet"
        validation_file = FEATURE_DIR / "validation.parquet"
        db.read_parquet(str(train_file)).create_view("development_features")
        folds, fold_meta, member_scores = [], [], {}
        for start in FOLDS:
            end = start + timedelta(days=VALIDATION_DAYS - 1)
            train, valid, _, meta = load_fold(db, columns, cats, start, end)
            fold_meta.append(meta)
            log(f"Fold {start}..{end}, fit through {meta['fit_through']} ({meta['train_rows']:,} rows)")
            predictions = fit_members(train, valid, original, categorical, parameters, ref_rounds, log)
            actual = valid["units_sold"].to_numpy(dtype=float)
            for i, name in enumerate(MEMBERS):
                member_scores.setdefault(name, []).append(score(actual, predictions[:, i]))
                log(f"  {name:18} WAPE {member_scores[name][-1]['wape']:.4%}")
            folds.append({"predictions": predictions, "actual": actual,
                          "trailing_mean": valid["sales_mean_28d"].to_numpy(dtype=float)})
            del train, valid

        log("Out-of-fold blend comparison (weights fitted on the other folds)")
        blends = leave_one_fold_out(list(MEMBERS), folds, REFERENCE, methods=METHODS)
        for method in METHODS:
            log(f"  {method:12} pooled {pooled(blends[method]):.4%}  folds "
                + ", ".join(f"{s['wape']:.4%}" for s in blends[method]))
        selected = choose_method(blends)
        stacked = {key: np.concatenate([f[key] for f in folds]) for key in ("predictions", "actual", "trailing_mean")}
        final = fit_blend(selected, list(MEMBERS), stacked["predictions"], stacked["actual"],
                          stacked["trailing_mean"], REFERENCE)
        final_alternatives = {
            method: fit_blend(method, list(MEMBERS), stacked["predictions"], stacked["actual"],
                              stacked["trailing_mean"], REFERENCE)
            for method in METHODS if method not in ("reference", selected)
        }
        selection = {
            "rule": "Minimum out-of-fold pooled WAPE with >=0.25 pp gain over the reference "
                    "and no fold more than 0.25 pp worse.",
            "selected": selected, "final_blend": final.as_dict(),
            "members": list(MEMBERS), "member_fold_scores": member_scores,
            "member_pooled_wape": {name: pooled(s) for name, s in member_scores.items()},
            "out_of_fold_blend_scores": blends,
            "out_of_fold_pooled_wape": {m: pooled(s) for m, s in blends.items()},
            "folds": fold_meta, "tier_edges_units_per_day": list(TIER_EDGES),
        }
        # Persist the decision before any latest-block labels are loaded.
        write_json(staged / "selection.json", selection)
        log(f"Frozen selection: {selected} -> {json.dumps(final.as_dict()['weights'])}")

        db.execute("DROP VIEW development_features")
        db.read_parquet([str(train_file), str(validation_file)]).create_view("development_features")
        train, valid, categories, meta = load_fold(db, columns, cats, latest_start, latest_end)
        if (meta["validation_rows"] != parts["validation"]["rows"]
                or meta["fit_through"] != manifest["preprocessing_fit_through"]):
            raise ValueError("Unexpected latest validation coverage")
        log(f"Latest development block {latest_start}..{latest_end}")
        predictions = fit_members(train, valid, original, categorical, parameters, ref_rounds, log)
        actual = valid["units_sold"].to_numpy(dtype=float)
        trailing = valid["sales_mean_28d"].to_numpy(dtype=float)
        forecasts = {name: predictions[:, i] for i, name in enumerate(MEMBERS)}
        forecasts[f"ensemble_{selected}"] = final.predict(predictions, trailing)
        for method, blend in final_alternatives.items():
            forecasts[f"ensemble_{method}"] = blend.predict(predictions, trailing)
        latest = {}
        for name, forecast in forecasts.items():
            latest[name] = {**score(actual, forecast),
                            "signed_bias_ratio": float((forecast - actual).sum() / actual.sum()),
                            "q_equal_y_hat": stocking_metrics(actual, forecast, costs["underage_cost"],
                                                              costs["overage_cost"])}
            log(f"  {name:22} WAPE {latest[name]['wape']:.4%}  NSC {latest[name]['q_equal_y_hat']['nsc']:.4f}")

        rows = valid[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        rows["y_hat"] = forecasts[f"ensemble_{selected}"]
        for name in MEMBERS:
            rows[f"y_hat_{name}"] = forecasts[name]
        db.from_df(rows).write_parquet(str(staged / "validation_predictions.parquet"), compression="zstd")
        write_json(staged / "validation_report.json", {
            **selection,
            "latest_development": {**meta, "scores": latest},
            "stocking_cost": {"underage_cost": costs["underage_cost"], "overage_cost": costs["overage_cost"]},
            "forecast_lead_days": FORECAST_LEAD, "holdout_read": False,
            "limitations": [
                "Latest development was used in earlier feature work; it is not an independent test.",
                "Member hyperparameters are fixed a priori, not tuned; only blend weights are learned.",
                "Random forest fits use a fixed 250,000-row sample; scores use every eligible row.",
                "NSC uses provisional costs and q equal to the forecast.",
            ],
            "versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__, "xgboost": xgb.__version__,
                         "scikit_learn": sklearn.__version__, "numpy": np.__version__},
        })
        staged.rename(output)
    log(f"Saved {output}")


if __name__ == "__main__":
    main()
