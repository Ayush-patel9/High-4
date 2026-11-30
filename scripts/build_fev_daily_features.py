"""Build the same cutoff-safe target-history and calendar features for both FEV datasets."""

import argparse
import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "fev_daily_development_v2"
FEATURES = [
    "sales_lag_14d", "sales_lag_21d", "sales_lag_28d", "sales_lag_42d", "sales_lag_56d",
    "sales_lag_364d", "sales_mean_7d", "sales_mean_28d", "sales_mean_56d", "sales_std_28d",
    "sales_nonzero_rate_28d", "sales_observed_days_28d", "day_of_week", "month", "day_of_month",
    "day_of_year", "week_of_year",
]
CALENDAR = {"day_of_week", "month", "day_of_month", "day_of_year", "week_of_year"}


def build_one(db, root, spec):
    panel = root / spec["panel_file"]
    cutoff = spec["training_cutoff"]
    start = spec["validation_start"]
    end = spec["validation_end"]
    output = root / f"{spec['name']}_features.parquet"
    db.read_parquet(str(panel)).create_view("daily_panel")
    expr = {
        "sales_lag_14d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_lag_21d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 21 DAY PRECEDING AND INTERVAL 21 DAY PRECEDING)",
        "sales_lag_28d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 28 DAY PRECEDING AND INTERVAL 28 DAY PRECEDING)",
        "sales_lag_42d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 42 DAY PRECEDING AND INTERVAL 42 DAY PRECEDING)",
        "sales_lag_56d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 56 DAY PRECEDING AND INTERVAL 56 DAY PRECEDING)",
        "sales_lag_364d": "max(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 364 DAY PRECEDING AND INTERVAL 364 DAY PRECEDING)",
        "sales_mean_7d": "avg(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 20 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_mean_28d": "avg(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 41 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_mean_56d": "avg(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 69 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_std_28d": "stddev_pop(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 41 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_nonzero_rate_28d": "avg(CASE WHEN units_sold > 0 THEN 1.0 ELSE 0.0 END) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 41 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "sales_observed_days_28d": "count(units_sold) OVER (PARTITION BY series_id ORDER BY date RANGE BETWEEN INTERVAL 41 DAY PRECEDING AND INTERVAL 14 DAY PRECEDING)",
        "day_of_week": "dayofweek(date)", "month": "month(date)", "day_of_month": "dayofmonth(date)",
        "day_of_year": "dayofyear(date)", "week_of_year": "weekofyear(date)",
    }
    projections = ",\n".join(f"({expr[name]})::DOUBLE AS {name}" for name in FEATURES)
    db.sql(f"""
        COPY (
            SELECT * FROM (
                SELECT series_id, store_id, date, units_sold, {projections}
                FROM daily_panel WHERE date <= DATE '{end}'
            ) complete_history
            WHERE date <= DATE '{cutoff}' OR date BETWEEN DATE '{start}' AND DATE '{end}'
            ORDER BY series_id, date
        ) TO '{str(output).replace(chr(92), '/')}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    stats = db.sql(f"""
        SELECT count(*) FILTER (WHERE date <= DATE '{cutoff}' AND units_sold IS NOT NULL AND isfinite(units_sold) AND units_sold >= 0) AS train_rows,
               count(*) FILTER (WHERE date BETWEEN DATE '{start}' AND DATE '{end}' AND units_sold IS NOT NULL AND isfinite(units_sold) AND units_sold >= 0) AS validation_rows,
               count(*) FILTER (WHERE date > DATE '{end}') AS post_validation_rows,
               max(date)::DATE AS max_materialized_date
        FROM read_parquet('{str(output).replace(chr(92), '/')}')
    """).fetchall()[0]
    if stats[2] or str(stats[3]) != end:
        raise ValueError(f"{spec['name']} features include rows outside development validation: {stats}")
    spec["features_file"] = output.name
    spec["feature_names"] = FEATURES
    spec["calendar_features"] = sorted(CALENDAR)
    spec["train_labeled_rows"] = stats[0]
    spec["validation_labeled_rows"] = stats[1]
    print(f"{spec['name']}: {stats[0]:,} fit rows, {stats[1]:,} validation rows", flush=True)
    db.execute("DROP VIEW daily_panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        for spec in manifest["datasets"].values():
            build_one(db, root, spec)
    manifest["feature_protocol"] = "Shared 17-feature target-history/calendar pipeline; all target history and rolling windows end at t-14; target-date promotions/oil prices excluded."
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
