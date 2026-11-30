"""Retrain and persist the best course-benchmark model on its frozen sample."""

import json
import argparse
from pathlib import Path

import duckdb
import numpy as np

from benchmark_retail_models import DEFAULT_OUTPUT, SEED, TRAIN_CAP, fit_predict
from train_m5_models import FEATURE_DIR, FROZEN_FEATURES, point_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-cap", type=int, default=TRAIN_CAP)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    winner = min(report["models"].values(), key=lambda row: row["wape"])
    if winner["family"] != "lightgbm_l1":
        raise ValueError("This script only persists the current LightGBM benchmark winner.")
    features = json.loads(FROZEN_FEATURES.read_text(encoding="utf-8"))["selected_features"]
    training = json.loads((FEATURE_DIR / "manifest.json").read_text(encoding="utf-8"))["partitions"]["train"]
    prediction_path = output / "lightgbm_l1.model"
    if prediction_path.exists():
        raise FileExistsError(prediction_path)

    with duckdb.connect(config={"threads": 6, "memory_limit": "6GB"}) as db:
        train = db.sql("SELECT date, units_sold, " + ", ".join(f'"{name}"' for name in features) +
                       " FROM read_parquet(?) WHERE date <= ? ORDER BY series_id, date",
                       params=[str(FEATURE_DIR / "train.parquet"), training["end_date"]]).df()
        validation = db.sql("SELECT units_sold, " + ", ".join(f'"{name}"' for name in features) +
                            " FROM read_parquet(?) ORDER BY series_id, date",
                            params=[str(FEATURE_DIR / "validation.parquet")]).df()
        rng = np.random.default_rng(SEED)
        sample_idx = np.sort(rng.choice(len(train), size=min(len(train), args.train_cap), replace=False))
        sample = train.iloc[sample_idx]
        x_train = sample[features].to_numpy(dtype=np.float32, na_value=np.nan)
        x_valid = validation[features].to_numpy(dtype=np.float32, na_value=np.nan)
        np.nan_to_num(x_train, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        np.nan_to_num(x_valid, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        y_train = sample.units_sold.to_numpy(dtype=np.float32)
        y_valid = validation.units_sold.to_numpy(dtype=np.float64)
        prediction, _, _ = fit_predict("lightgbm_l1", x_train, y_train, x_valid, features,
                                       save_path=prediction_path)
        metrics = point_metrics(y_valid, prediction)
        if not np.isclose(metrics["wape"], winner["wape"], rtol=1e-8, atol=1e-10):
            prediction_path.unlink(missing_ok=True)
            raise ValueError("Persisted model did not reproduce the benchmark winner score.")

    card = {
        "model": "LightGBM L1 course-benchmark winner",
        "artifact": prediction_path.name,
        "wape": metrics["wape"],
        "validation_rows": report["validation_rows"],
        "validation_start": report["validation_start"],
        "validation_end": report["validation_end"],
        "forecast_lead_days": 14,
        "training_rows_used": len(sample),
        "training_rows_available": len(train),
        "training_cutoff": training["end_date"],
        "training_sample_seed": SEED,
        "holdout_accessed": False,
        "not_promoted": "The full-data Phase 7 reference and Round 3 ensemble have lower WAPE on this validation block.",
    }
    card_path = output / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {prediction_path}; validation WAPE {metrics['wape']:.4%}")


if __name__ == "__main__":
    main()
