"""Recompute comparison error segments from saved development validation predictions."""

import json
import argparse
from pathlib import Path

import duckdb

from benchmark_retail_models import DEFAULT_OUTPUT, error_segments, volume_zero_groups
from train_m5_models import FEATURE_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    prediction_path = output / "validation_predictions.parquet"
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        db.read_parquet(str(prediction_path)).create_view("benchmark_predictions")
        valid = db.sql("SELECT series_id, date, units_sold FROM benchmark_predictions ORDER BY series_id, date").df()
        names = list(report["models"])
        predictions = {name: db.sql(f"SELECT pred_{name} FROM benchmark_predictions ORDER BY series_id, date")
                       .fetchnumpy()[f"pred_{name}"] for name in names}
        groups = volume_zero_groups(db, FEATURE_DIR / "train.parquet", valid.series_id.unique())
    report["error_analysis"] = error_segments(valid, predictions, groups)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Updated daily and grouped error analysis in {report_path}")


if __name__ == "__main__":
    main()
