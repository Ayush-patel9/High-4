"""Score a frozen round-1 blend on additional earlier folds without refitting its weights.

Round 1 learned its weights on the Apr, Aug and Oct 2015 folds. This script
refits only the members with nonzero weight on other earlier folds (same
features, parameters and fit cutoffs as round 1) and applies the saved weights
unchanged, so these folds are out-of-sample for the blend. Never reads the holdout.
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

from ensemble_m5 import DERIVED, EXTRA, IDS, LGB_VARIANTS, REFERENCE, add_derived
from ensemble_m5_extended import CACHE, SEASONAL_FOLDS, FOLDS, THREADS
from m5_ensemble_weights import Blend, pooled, score
from split_m5_data import VALIDATION_DAYS
from train_m5_models import FROZEN_FEATURES, OUTPUT, fit_model, load_fold, predict


def load_blend(selection):
    spec = selection["final_blend"]
    names = selection["members"]
    def vector(weights):
        # Files written before the 1e-5 cutoff keep ~5e-7 IRLS residue on unused
        # members; dropping it changes forecasts by under 1e-5 units per row.
        w = np.array([weights.get(name, 0.0) for name in names])
        return np.where(w < 1e-5, 0.0, w)
    if spec["method"] == "tiered_l1":
        weights = {int(tier): vector(w) for tier, w in spec["weights"].items()}
    elif spec["method"] == "reference":
        weights = None
    else:
        weights = vector(spec["weights"])
    return Blend(spec["method"], names, weights, REFERENCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("models/m5_ensemble/selection.json"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    selection = json.loads(args.selection.read_text())
    blend = load_blend(selection)
    if blend.method == "reference":
        weight_rows = [np.eye(len(blend.names))[blend.names.index(REFERENCE)]]
    elif blend.method == "tiered_l1":
        weight_rows = list(blend.weights.values())
    else:
        weight_rows = [blend.weights]
    # The reference is always refit so the report can compare against it.
    used = [n for i, n in enumerate(blend.names) if n == REFERENCE or max(w[i] for w in weight_rows) > 0]
    frozen = json.loads(FROZEN_FEATURES.read_bytes().replace(b"\r\n", b"\n"))
    phase7 = json.loads((OUTPUT / "validation_report.json").read_text())
    original, categorical = frozen["selected_features"], frozen["selected_categorical_features"]
    params = {**phase7["point_configuration"]["parameters"], "num_threads": THREADS}
    ref_rounds = phase7["point_configuration"]["rounds"]
    features = list(dict.fromkeys(original + EXTRA + DERIVED + IDS))
    loaded = list(dict.fromkeys(original + EXTRA + IDS + [f"sales_lag_{d}d" for d in (14, 21, 28, 35, 42, 56)]))
    cats = list(dict.fromkeys(categorical + IDS))
    new_folds = [f for f in SEASONAL_FOLDS if f not in FOLDS]
    print(f"Frozen {blend.method} blend; refitting members with weight: {used}", flush=True)

    results = {"blend": [], "reference": []}
    meta = []
    with duckdb.connect(config={"threads": 8, "memory_limit": "8GB"}) as db:
        db.read_parquet(str(CACHE / "train_only.parquet")).create_view("development_features")
        for start in new_folds:
            end = start + timedelta(days=VALIDATION_DAYS - 1)
            train, valid, _, fold = load_fold(db, loaded, cats, start, end)
            meta.append(fold)
            for frame in (train, valid):
                add_derived(frame)
            matrix = np.zeros((len(valid), len(blend.names)))
            for i, name in enumerate(blend.names):
                if name not in used:
                    continue
                if name == REFERENCE:
                    model = fit_model(train, original, categorical, params, {}, ref_rounds)
                    matrix[:, i] = predict(model, valid, original, ref_rounds)
                    continue
                spec = LGB_VARIANTS[name]
                frame = train
                if spec.get("log_target"):
                    frame = train[["date", *features]].assign(units_sold=np.log1p(train["units_sold"]))
                model = fit_model(frame, features, [c for c in cats if c in features], params,
                                  spec["changes"], spec["rounds"])
                raw = model.predict(valid[features], num_iteration=spec["rounds"], num_threads=THREADS)
                matrix[:, i] = np.maximum(np.expm1(raw) if spec.get("log_target") else raw, 0)
            actual = valid["units_sold"].to_numpy(dtype=float)
            forecast = blend.predict(matrix, valid["sales_mean_28d"].to_numpy(dtype=float))
            results["blend"].append(score(actual, forecast))
            results["reference"].append(score(actual, matrix[:, blend.names.index(REFERENCE)]))
            print(f"{start}: reference {results['reference'][-1]['wape']:.4%}  "
                  f"frozen blend {results['blend'][-1]['wape']:.4%}", flush=True)
            del train, valid
    report = {
        "selection_file": str(args.selection), "method": blend.method, "refit_members": used,
        "folds": meta, "scores": results, "pooled_wape": {k: pooled(v) for k, v in results.items()},
        "note": "Weights frozen from the original three folds; these folds are out-of-sample for them.",
        "holdout_read": False,
    }
    args.report.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"Pooled: reference {report['pooled_wape']['reference']:.4%}, "
          f"frozen blend {report['pooled_wape']['blend']:.4%}. Saved {args.report}", flush=True)


if __name__ == "__main__":
    main()
