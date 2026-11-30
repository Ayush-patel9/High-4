"""Round-2 ensemble: extended 14-day-safe features, scale-normalized L1 and checkpointed rounds.

Protocol (same as ensemble_m5.py; never reads the holdout):
1. Build extended features from the *training* split only and fit every member on
   each earlier fold with labels through the fold's first forecast cutoff.
2. Choose each member's boosting rounds from fixed checkpoints by pooled WAPE on
   the earlier folds, then learn blend weights out-of-fold (leave one fold out).
3. Write the selection, then build latest-block features and score them once.
The latest block informed earlier feature work and is NOT an unbiased test.
"""
import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import sklearn
import xgboost as xgb

from ensemble_m5 import DERIVED as ROUND1_DERIVED, LGB_VARIANTS as ROUND1_VARIANTS, add_derived
from m5_ensemble_weights import METHODS, choose_method, fit_blend, leave_one_fold_out, pooled, score
from m5_extended_features import build_extended_features, extended_names
from split_m5_data import FORECAST_LEAD, SPLIT_DIR, TRAIN_FILE, VALIDATION_DAYS, VALIDATION_FILE
from train_m5_models import (
    FEATURE_DIR, FITTED_PREDICTORS, FROZEN_FEATURES, OUTPUT, PROJECT, fit_model, load_fold,
    predict, stocking_metrics, matches_feature_digest,
)


HOLDOUT_START = date(2016, 1, 9)
FOLDS = (date(2015, 4, 4), date(2015, 8, 8), date(2015, 10, 3))
THREADS = 14
SEED = 42
REFERENCE = "lgb_l1_reference"
IDS = ["item_id", "store_id"]
EXTRA = ["sales_lag_35d", "snap_CA", "is_independence_day"]
CACHE = PROJECT / "data" / "features_extended"
BASE = {
    "objective": "regression_l1", "learning_rate": 0.05, "lambda_l2": 2.0, "verbosity": -1,
    "deterministic": True, "force_col_wise": True, "bagging_freq": 1,
    "cat_smooth": 30.0, "cat_l2": 20.0, "min_data_per_group": 200,
}
# Fixed before the run; only the checkpoint (number of rounds) is chosen on the earlier folds.
# A first pass on fold 1 only (Apr 2015) showed 255-leaf members overfitting the
# extended features (L1 64.67%, log-Huber 68.48%) while 127 leaves with 50% feature
# sampling reached 64.06% versus 64.87% for the reference. A scale-normalized L1
# target (y / level with weight = level) scored 65.74% and took ~36 min per fit
# because weighted L1 leaf medians are slow, so it was dropped.
REGULARIZED = {"num_leaves": 127, "min_data_in_leaf": 500, "feature_fraction": 0.5, "bagging_fraction": 0.7}
LGB_MEMBERS = {
    "lgb_l1_ext_wide": dict(checkpoints=(300, 500, 800), params={**REGULARIZED, "seed": 2}),
    "lgb_l1_ext_wide_s2": dict(checkpoints=(300, 500, 800), params={**REGULARIZED, "seed": 22}),
    "lgb_l1_ext_small": dict(checkpoints=(400, 700, 1000), params={
        "num_leaves": 63, "min_data_in_leaf": 800, "feature_fraction": 0.4, "bagging_fraction": 0.7,
        "seed": 6}),
    # Round 1 gave log-Huber ~40% weight on the two high-volume tiers.
    "lgb_huber_log_ext": dict(checkpoints=(300, 500), log_target=True, params={
        "objective": "huber", "alpha": 1.0, **REGULARIZED, "seed": 5}),
    "lgb_tweedie_ext": dict(checkpoints=(400, 700), params={
        "objective": "tweedie", "tweedie_variance_power": 1.2, **REGULARIZED, "min_data_in_leaf": 300,
        "seed": 4}),
}
XGB_MEMBERS = {
    "xgb_l1_ext": dict(checkpoints=(350,), params={
        "objective": "reg:absoluteerror", "max_depth": 10, "eta": 0.06, "min_child_weight": 300,
        "subsample": 0.8, "colsample_bytree": 0.6, "lambda": 2.0, "max_bin": 256}),
}
# The "diverse" profile's out-of-fold blend put zero weight on log-Huber, Tweedie,
# XGBoost and the weekday baseline, and ~1/3 on each extended L1 member, each of
# which was still improving at its largest checkpoint. "l1_long" therefore
# bags more seeds of those L1 members with longer checkpoints.
SMALL = {"num_leaves": 63, "min_data_in_leaf": 800, "feature_fraction": 0.4, "bagging_fraction": 0.7}
L1_LONG = {
    **{f"lgb_l1_ext_wide_s{seed}": dict(checkpoints=(800, 1200, 1600), params={**REGULARIZED, "seed": seed})
       for seed in (2, 22, 222)},
    **{f"lgb_l1_ext_small_s{seed}": dict(checkpoints=(1000, 1500, 2000), params={**SMALL, "seed": seed})
       for seed in (6, 66)},
}
# Round 2's extended members won on the three original folds but lost to round 1
# on the Thanksgiving-New Year latest block, which no original fold resembles.
# "combined" lets one out-of-fold blend choose among round 1's members (exact
# round-1 features and parameters) and round 2's extended L1 members; it is meant
# to be run with --folds covering more seasons (see SEASONAL_FOLDS).
COMBINED = {
    **{f"r1_{name}": dict(checkpoints=(ROUND1_VARIANTS[name]["rounds"],), round1=True,
                          log_target=ROUND1_VARIANTS[name].get("log_target", False),
                          params=ROUND1_VARIANTS[name]["changes"])
       for name in ("lgb_l1_ids", "lgb_huber_log")},
    "lgb_l1_ext_wide": dict(checkpoints=(500, 800), params={**REGULARIZED, "seed": 2}),
    "lgb_l1_ext_small": dict(checkpoints=(700, 1000), params={**SMALL, "seed": 6}),
    # Least-biased member in December and best NSC on the latest block; zero weight on
    # the three non-holiday folds, so it is included for the holiday-season fold.
    "lgb_tweedie_ext": LGB_MEMBERS["lgb_tweedie_ext"],
    # One regularized model per store. Item identity remains categorical, while
    # store identity is removed because it is constant inside each specialist.
    # A shared blend weight lets validation decide whether store specialization
    # helps without fitting four separate policy weights.
    "lgb_l1_store_specialist": dict(checkpoints=(300, 500), store_specialist=True, params={
        "objective": "regression_l1", "learning_rate": 0.05, "lambda_l2": 4.0,
        "num_leaves": 31, "min_data_in_leaf": 500, "feature_fraction": 0.6,
        "bagging_fraction": 0.7, "bagging_freq": 1, "cat_smooth": 50.0,
        "cat_l2": 30.0, "min_data_per_group": 250, "seed": 31}),
}
SPECIALIST_ONLY = {"lgb_l1_store_specialist": COMBINED["lgb_l1_store_specialist"]}
PROFILES = {"diverse": (LGB_MEMBERS, XGB_MEMBERS), "l1_long": (L1_LONG, {}),
            "combined": (COMBINED, {}), "store_specialist": (SPECIALIST_ONLY, {})}
# Earlier development windows spanning the holdout's seasons (Jan-Jun) and the
# prior holiday season, in addition to the original three folds.
SEASONAL_FOLDS = (date(2014, 11, 29), date(2015, 1, 10), date(2015, 2, 21), *FOLDS)


def member_names(lgb_members, xgb_members):
    return (REFERENCE, *lgb_members, *xgb_members, "weekday_baseline")


def scale_of(frame):
    """Series level known at t - 14; floors keep near-dead series from dominating."""
    level = frame["sales_mean_84d"].fillna(frame["sales_mean_28d"]).fillna(frame["item_mean_store_sales_28d"])
    return np.maximum(level.fillna(1.0).to_numpy(dtype=float), 0.2)


def add_ratios(frame):
    add_derived(frame)  # round-1 weekday-lag summaries; also casts snap_CA / is_independence_day
    frame["share_of_item"] = (frame["sales_mean_28d"] / (frame["item_mean_store_sales_28d"] + 0.05)).astype("float32")
    frame["trend_7_56"] = (frame["sales_mean_7d"] / (frame["sales_mean_56d"] + 0.1)).astype("float32")
    frame["trend_28_182"] = (frame["sales_mean_28d"] / (frame["sales_mean_182d"] + 0.1)).astype("float32")
    frame["store_trend_7_28"] = (frame["store_total_mean_7d"] / frame["store_total_mean_28d"]).astype("float32")
    frame["annual_weekday_mean"] = frame[["sales_lag_357d", "sales_lag_364d", "sales_lag_371d"]].mean(axis=1).astype("float32")
    if "dept_total_ly_28d" in frame:
        # Last year's lift from the visible window to the target period, and this year's growth.
        frame["series_lift_ly"] = (frame["sales_annual_mean_15d"] / (frame["sales_mean_ly_28d"] + 0.1)).astype("float32")
        frame["item_lift_ly"] = (frame["item_mean_ly_target_15d"] / (frame["item_mean_ly_28d"] + 0.05)).astype("float32")
        frame["store_lift_ly"] = (frame["store_total_ly_target_15d"] / frame["store_total_ly_28d"]).astype("float32")
        frame["dept_lift_ly"] = (frame["dept_total_ly_target_15d"] / frame["dept_total_ly_28d"]).astype("float32")
        frame["dept_growth_yoy"] = (frame["dept_total_mean_28d"] / frame["dept_total_ly_28d"]).astype("float32")
        frame["lifted_level_dept"] = (frame["sales_mean_28d"] * frame["dept_lift_ly"]).astype("float32")
        frame["lifted_level_item"] = (frame["sales_mean_28d"] * frame["item_lift_ly"].clip(0, 5)).astype("float32")
    if "price_lag_21d" in frame:
        frame["price_ratio_21_77"] = (frame["price_lag_21d"] / frame["price_mean_77d"]).astype("float32")


RATIOS = ["share_of_item", "trend_7_56", "trend_28_182", "store_trend_7_28", "annual_weekday_mean"]
LIFT_RATIOS = ["series_lift_ly", "item_lift_ly", "store_lift_ly", "dept_lift_ly", "dept_growth_yoy",
               "lifted_level_dept", "lifted_level_item"]
HOLIDAY_COLUMNS = ["days_to_thanksgiving", "days_to_christmas", "days_to_new_year"]


def holiday_mask(frame):
    """Rows within 10 days of Thanksgiving, Christmas or New Year (calendar rule, known in advance)."""
    return frame[HOLIDAY_COLUMNS].notna().any(axis=1).to_numpy()


def fit_members(train, valid, original, categorical, phase7_params, ref_rounds, features, log,
                lgb_members, xgb_members, round1_features):
    for frame in (train, valid):
        add_ratios(frame)
    cats = list(dict.fromkeys(categorical + IDS))
    out = {}

    def timed(name, make):
        began = time.time()
        result = make()
        out[name] = {k: np.maximum(np.asarray(v, dtype=float), 0) for k, v in result.items()}
        log(f"    {name:18} {time.time() - began:6.0f}s")

    timed(REFERENCE, lambda: {ref_rounds: predict(
        fit_model(train, original, categorical, phase7_params, {}, ref_rounds), valid, original, ref_rounds)})

    for name, spec in lgb_members.items():
        def run(spec=spec):
            columns = round1_features if spec.get("round1") else features
            specialist = spec.get("store_specialist", False)
            if specialist:
                columns = [c for c in columns if c != "store_id"]
            base = phase7_params if spec.get("round1") else BASE
            params = {**base, **spec["params"], "num_threads": THREADS}
            label = train["units_sold"].to_numpy(dtype=float)
            weight = None
            if spec.get("scaled"):
                s = scale_of(train)
                label, weight = label / s, s
            if spec.get("log_target"):
                label = np.log1p(label)
            categorical = [c for c in cats if c in columns]
            factor = scale_of(valid) if spec.get("scaled") else 1.0
            inverse = np.expm1 if spec.get("log_target") else (lambda x: x)
            if specialist:
                predictions = {c: np.full(len(valid), np.nan, dtype=float) for c in spec["checkpoints"]}
                for store in sorted(train["store_id"].dropna().unique().tolist()):
                    train_mask = train["store_id"].eq(store).to_numpy()
                    valid_mask = valid["store_id"].eq(store).to_numpy()
                    if not train_mask.any() or not valid_mask.any():
                        raise ValueError(f"Store specialist has no training or validation rows: {store}")
                    local_train = train.loc[train_mask]
                    local_label = label[train_mask]
                    data = lgb.Dataset(local_train[columns], label=local_label,
                                       weight=None if weight is None else weight[train_mask],
                                       categorical_feature=categorical)
                    model = lgb.train(params, data, num_boost_round=max(spec["checkpoints"]))
                    local_valid = valid.loc[valid_mask]
                    local_factor = factor[valid_mask] if isinstance(factor, np.ndarray) else factor
                    for checkpoint in spec["checkpoints"]:
                        predictions[checkpoint][valid_mask] = local_factor * inverse(
                            model.predict(local_valid[columns], num_iteration=checkpoint, num_threads=THREADS)
                        )
                if any(not np.isfinite(values).all() for values in predictions.values()):
                    raise ValueError("Store specialists did not predict every validation row")
                return predictions
            data = lgb.Dataset(train[columns], label=label, weight=weight,
                               categorical_feature=categorical)
            model = lgb.train(params, data, num_boost_round=max(spec["checkpoints"]))
            return {c: factor * inverse(model.predict(valid[columns], num_iteration=c, num_threads=THREADS))
                    for c in spec["checkpoints"]}
        timed(name, run)

    if xgb_members:
        dtrain = xgb.DMatrix(train[features], label=train["units_sold"], enable_categorical=True, nthread=THREADS)
        dvalid = xgb.DMatrix(valid[features], enable_categorical=True, nthread=THREADS)
    for name, spec in xgb_members.items():
        def run(spec=spec):
            params = {**spec["params"], "tree_method": "hist", "nthread": THREADS, "seed": SEED,
                      "max_cat_to_onehot": 8, "verbosity": 0}
            booster = xgb.train(params, dtrain, num_boost_round=max(spec["checkpoints"]))
            return {c: booster.predict(dvalid, iteration_range=(0, c)) for c in spec["checkpoints"]}
        timed(name, run)
    if xgb_members:
        del dtrain, dvalid

    timed("weekday_baseline", lambda: {0: valid["weekday_median_8w"].fillna(valid["sales_mean_28d"])
                                       .fillna(valid["series_average"]).to_numpy()})
    return out


def build_cache(db, files, destination, include_price, include_lift=False):
    db.read_parquet([str(f) for f in files]).create_view("development")
    [(holdout_rows, duplicates)] = db.sql("""
        SELECT count(*) FILTER (WHERE date >= ?), count(*) - count(DISTINCT (series_id, date)) FROM development
    """, params=[HOLDOUT_START]).fetchall()
    if holdout_rows or duplicates:
        raise ValueError("Development input contains holdout dates or duplicate keys")
    build_extended_features(db, include_price=include_price, include_lift=include_lift)
    db.table("features").write_parquet(str(destination), compression="zstd")
    db.execute("DROP TABLE features")
    db.execute("DROP VIEW development")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models/m5_ensemble_extended"))
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--lagged-price", action="store_true",
                        help="Add completed-week price lags (t-21 and earlier); off by project default")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="diverse",
                        help="Member set: diverse, l1_long, combined, or isolated per-store specialist challenger")
    parser.add_argument("--seasonal-lift", action="store_true",
                        help="Add last-year seasonal-lift and year-over-year growth features")
    parser.add_argument("--holiday-fallback", action="store_true",
                        help="Also consider tiered_holiday_ref (reference near Thanksgiving/Christmas/New Year)")
    parser.add_argument("--seasonal-folds", action="store_true",
                        help="Select on six earlier folds spanning more seasons instead of the original three")
    args = parser.parse_args()
    lgb_members, xgb_members = PROFILES[args.profile]
    members = member_names(lgb_members, xgb_members)
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")

    frozen_bytes = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(frozen_bytes)
    manifest = json.loads((FEATURE_DIR / "manifest.json").read_text())
    phase7 = json.loads((OUTPUT / "validation_report.json").read_text())
    original = frozen["selected_features"]
    categorical = frozen["selected_categorical_features"]
    if (not frozen["frozen"] or not matches_feature_digest(frozen_bytes, phase7["frozen_predictors_sha256"])
            or set(original) & FITTED_PREDICTORS):
        raise ValueError("Expected the audited Phase 7 predictor list")
    parts = manifest["partitions"]
    latest_start = date.fromisoformat(parts["validation"]["start_date"])
    latest_end = date.fromisoformat(parts["validation"]["end_date"])
    folds_used = SEASONAL_FOLDS if args.seasonal_folds else FOLDS
    if not latest_end < HOLDOUT_START or any(f + timedelta(days=VALIDATION_DAYS - 1) >= latest_start for f in folds_used):
        raise ValueError("Tuning folds, latest block and holdout must be disjoint")
    phase7_params = {**phase7["point_configuration"]["parameters"], "num_threads": THREADS}
    ref_rounds = phase7["point_configuration"]["rounds"]
    costs = phase7["stocking_cost"]
    extended = extended_names(include_price=args.lagged_price, include_lift=args.seasonal_lift)
    loaded = list(dict.fromkeys(original + EXTRA + IDS + extended + ["sales_lag_364d"]))
    features = list(dict.fromkeys(original + EXTRA + extended + RATIOS + IDS
                                  + (["price_ratio_21_77"] if args.lagged_price else [])
                                  + (LIFT_RATIOS if args.seasonal_lift else [])))
    cats = list(dict.fromkeys(categorical + IDS))
    round1_features = list(dict.fromkeys(original + EXTRA + ROUND1_DERIVED + IDS))
    suffix = ("_price" if args.lagged_price else "") + ("_lift" if args.seasonal_lift else "")

    def log(message):
        print(message, flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".m5-ensemble-ext-") as work, duckdb.connect(
        config={"threads": 8, "memory_limit": "8GB", "temp_directory": str(Path(work) / "spill"),
                "preserve_insertion_order": False}
    ) as db:
        staged = Path(work) / "results"
        staged.mkdir()
        train_cache = CACHE / f"train_only{suffix}.parquet"
        if not train_cache.exists():
            log("Building extended features from the training split only")
            build_cache(db, [args.split_dir / TRAIN_FILE], train_cache, args.lagged_price, args.seasonal_lift)
        db.read_parquet(str(train_cache)).create_view("development_features")

        folds, fold_meta, raw = [], [], {}
        for start in folds_used:
            end = start + timedelta(days=VALIDATION_DAYS - 1)
            train, valid, _, meta = load_fold(db, loaded, cats, start, end)
            fold_meta.append(meta)
            log(f"Fold {start}..{end}, fit through {meta['fit_through']} ({meta['train_rows']:,} rows)")
            predictions = fit_members(train, valid, original, categorical, phase7_params, ref_rounds, features, log,
                                      lgb_members, xgb_members, round1_features)
            actual = valid["units_sold"].to_numpy(dtype=float)
            for name, by_round in predictions.items():
                for rounds, forecast in by_round.items():
                    raw.setdefault((name, rounds), []).append(score(actual, forecast))
                    log(f"  {name:18} {rounds:5} WAPE {raw[(name, rounds)][-1]['wape']:.4%}")
            folds.append({"by_member": predictions, "actual": actual,
                          "trailing_mean": valid["sales_mean_28d"].to_numpy(dtype=float),
                          "holiday": holiday_mask(valid)})
            # Keep fold predictions so later blend methods can be compared without refitting.
            np.savez_compressed(staged / f"fold_{start.isoformat()}.npz", actual=actual,
                                trailing_mean=folds[-1]["trailing_mean"], holiday=folds[-1]["holiday"],
                                **{f"{n}__{r}": v for n, by in predictions.items() for r, v in by.items()})
            del train, valid

        chosen_rounds = {name: min((r for (n, r) in raw if n == name), key=lambda r: (pooled(raw[(name, r)]), r))
                         for name in members}
        log("Selected rounds: " + json.dumps(chosen_rounds))
        blend_folds = [{"predictions": np.column_stack([f["by_member"][n][chosen_rounds[n]] for n in members]),
                        "actual": f["actual"], "trailing_mean": f["trailing_mean"], "holiday": f["holiday"]}
                       for f in folds]
        methods = METHODS if args.holiday_fallback else tuple(m for m in METHODS if m != "tiered_holiday_ref")
        blends = leave_one_fold_out(list(members), blend_folds, REFERENCE, methods=methods)
        for method in methods:
            log(f"  {method:12} pooled {pooled(blends[method]):.4%}  folds "
                + ", ".join(f"{s['wape']:.4%}" for s in blends[method]))
        selected = choose_method(blends)
        stacked = {k: np.concatenate([f[k] for f in blend_folds])
                   for k in ("predictions", "actual", "trailing_mean", "holiday")}
        fitted = {m: fit_blend(m, list(members), stacked["predictions"], stacked["actual"],
                               stacked["trailing_mean"], REFERENCE, stacked["holiday"]) for m in methods}
        selection = {
            "rule": "Rounds: min pooled earlier-fold WAPE per member. Blend: min out-of-fold pooled WAPE "
                    "with >=0.25 pp gain over the reference and no fold >0.25 pp worse.",
            "selected": selected, "final_blend": fitted[selected].as_dict(),
            "all_final_blends": {m: b.as_dict() for m, b in fitted.items()},
            "members": list(members), "chosen_rounds": chosen_rounds, "features": features,
            "lagged_price": args.lagged_price, "profile": args.profile, "seasonal_folds": args.seasonal_folds, "seasonal_lift": args.seasonal_lift, "holiday_fallback": args.holiday_fallback,
            "member_trials": [{"member": n, "rounds": r, "pooled_wape": pooled(s), "folds": s}
                              for (n, r), s in raw.items()],
            "out_of_fold_blend_scores": blends,
            "out_of_fold_pooled_wape": {m: pooled(s) for m, s in blends.items()},
            "folds": fold_meta,
        }
        # Persist the decision before the latest block's features or labels are read.
        (staged / "selection.json").write_text(json.dumps(selection, indent=2, default=float) + "\n")
        log(f"Frozen selection: {selected}")

        db.execute("DROP VIEW development_features")
        latest_file = Path(work) / "latest_features.parquet"
        log("Building extended features from training + latest development partitions")
        build_cache(db, [args.split_dir / TRAIN_FILE, args.split_dir / VALIDATION_FILE], latest_file,
                    args.lagged_price, args.seasonal_lift)
        db.read_parquet(str(latest_file)).create_view("development_features")
        train, valid, _, meta = load_fold(db, loaded, cats, latest_start, latest_end)
        if (meta["validation_rows"] != parts["validation"]["rows"]
                or meta["fit_through"] != manifest["preprocessing_fit_through"]):
            raise ValueError("Unexpected latest validation coverage")
        log(f"Latest development block {latest_start}..{latest_end}")
        predictions = fit_members(train, valid, original, categorical, phase7_params, ref_rounds, features, log,
                                      lgb_members, xgb_members, round1_features)
        matrix = np.column_stack([predictions[n][chosen_rounds[n]] for n in members])
        actual = valid["units_sold"].to_numpy(dtype=float)
        trailing = valid["sales_mean_28d"].to_numpy(dtype=float)
        holiday = holiday_mask(valid)
        forecasts = {n: matrix[:, i] for i, n in enumerate(members)}
        forecasts.update({f"ensemble_{m}": b.predict(matrix, trailing, holiday)
                          for m, b in fitted.items() if m != "reference"})
        latest = {}
        for name, forecast in forecasts.items():
            latest[name] = {**score(actual, forecast),
                            "signed_bias_ratio": float((forecast - actual).sum() / actual.sum()),
                            "q_equal_y_hat": stocking_metrics(actual, forecast, costs["underage_cost"],
                                                              costs["overage_cost"])}
            log(f"  {name:22} WAPE {latest[name]['wape']:.4%}  NSC {latest[name]['q_equal_y_hat']['nsc']:.4f}")
        rows = valid[["series_id", "date", "forecast_cutoff", "units_sold"]].copy()
        rows["y_hat"] = fitted[selected].predict(matrix, trailing, holiday)
        for name in members:
            rows[f"y_hat_{name}"] = forecasts[name]
        db.from_df(rows).write_parquet(str(staged / "validation_predictions.parquet"), compression="zstd")
        (staged / "validation_report.json").write_text(json.dumps({
            **selection, "latest_development": {**meta, "scores": latest},
            "stocking_cost": {"underage_cost": costs["underage_cost"], "overage_cost": costs["overage_cost"]},
            "forecast_lead_days": FORECAST_LEAD, "holdout_read": False,
            "limitations": [
                "Latest development was used in earlier feature work; it is not an independent test.",
                "Member rounds were chosen on the same earlier folds used for blend weights.",
                "NSC uses provisional costs and q equal to the forecast.",
                *(["Lagged prices assume weekly records are available one week after the week ends."]
                  if args.lagged_price else []),
            ],
            "versions": {"duckdb": duckdb.__version__, "lightgbm": lgb.__version__, "xgboost": xgb.__version__,
                         "scikit_learn": sklearn.__version__, "numpy": np.__version__},
        }, indent=2, default=float) + "\n")
        staged.rename(output)
    log(f"Saved {output}")


if __name__ == "__main__":
    main()
