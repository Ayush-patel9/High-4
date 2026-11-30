import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from m5_feature_sql import EXTRA_CALENDAR, build_feature_table, historical
from split_m5_data import DATA_DIR, FORECAST_LEAD, SPLIT_DIR, TRAIN_FILE, VALIDATION_FILE, VALID_SALES


OUTPUT = DATA_DIR / "features"
SELECTION = DATA_DIR.parent / "reports" / "m5_feature_selection.json"
GROUPS = ("recent_lags", "rolling_history", "calendar", "annual_history", "item_and_store")
EXTRA_FEATURES = {
    "sales_lag_35d": historical("max(units_sold)", 35, 35),
    "sales_zero_fraction_28d": historical("avg((units_sold = 0)::INT)", 41),
    **EXTRA_CALENDAR,
    "is_new_years_day": "(month(date) = 1 AND day(date) = 1)",
    "is_independence_day": "(month(date) = 7 AND day(date) = 4)",
    "is_thanksgiving": "(month(date) = 11 AND day(date) BETWEEN 22 AND 28 AND isodow(date) = 4)",
    "is_christmas_day": "(month(date) = 12 AND day(date) = 25)",
}
SCALED_FEATURES = (
    "sales_lag_14d", "sales_lag_21d", "sales_lag_28d", "sales_lag_35d", "sales_lag_42d",
    "sales_lag_56d", "sales_lag_364d", "sales_mean_7d", "sales_mean_28d", "sales_mean_56d",
    "sales_std_28d", "sales_annual_mean_15d",
)
SMOOTHING_OBSERVATIONS = 20
KEYS_AND_TARGET = ("series_id", "item_id", "store_id", "date", "units_sold",
                   "forecast_cutoff", "preprocessing_cutoff")


def fit_preprocessing(db, fit_through):
    db.execute(f"""
        CREATE TEMP VIEW fitting_rows AS
        SELECT * FROM features WHERE date <= DATE '{fit_through.isoformat()}' AND units_sold IS NOT NULL
    """)
    db.execute("""
        CREATE TEMP TABLE fit_dates AS
        SELECT day::DATE AS date
        FROM generate_series((SELECT min(date) FROM fitting_rows), ?::DATE, INTERVAL 1 DAY) dates(day)
    """, [fit_through])

    moments = {"target_count": "count(units_sold)", "target_sum": "sum(units_sold)"}
    for name in SCALED_FEATURES:
        moments[f"{name}_count"] = f"count({name})"
        moments[f"{name}_sum"] = f"sum({name}::DOUBLE)"
        moments[f"{name}_squares"] = f"sum({name}::DOUBLE * {name}::DOUBLE)"
    daily = ", ".join(f"{expr} AS {name}" for name, expr in moments.items())
    running = ", ".join(f"sum({name}) OVER through_date AS {name}" for name in moments)
    db.execute(f"""
        CREATE TEMP TABLE preprocessing_history AS
        WITH daily AS (SELECT date, {daily} FROM fitting_rows GROUP BY date)
        SELECT date, {running}
        FROM fit_dates LEFT JOIN daily USING (date)
        WINDOW through_date AS (ORDER BY date ROWS UNBOUNDED PRECEDING)
    """)

    for key, name in (("item_id", "item"), ("store_id", "store")):
        db.execute(f"""
            CREATE TEMP TABLE {name}_codes AS
            WITH categories AS (SELECT {key}, min(date) AS first_seen FROM fitting_rows GROUP BY {key})
            SELECT *, (row_number() OVER (ORDER BY first_seen, {key}) - 1)::INTEGER AS code
            FROM categories
        """)
        db.execute(f"""
            CREATE TEMP TABLE {name}_history AS
            WITH daily AS (
                SELECT {key}, date, sum(units_sold) AS target_sum, count(units_sold) AS target_count
                FROM fitting_rows GROUP BY {key}, date
            )
            SELECT category.{key}, dates.date, sum(daily.target_sum) OVER through_date AS target_sum,
                   sum(daily.target_count) OVER through_date AS target_count
            FROM {name}_codes AS category
            JOIN fit_dates AS dates ON dates.date >= category.first_seen
            LEFT JOIN daily ON daily.{key} = category.{key} AND daily.date = dates.date
            WINDOW through_date AS (PARTITION BY category.{key} ORDER BY dates.date ROWS UNBOUNDED PRECEDING)
        """)


def scaled_expression(name):
    count = f"nullif(p.{name}_count, 0)"
    mean = f"(p.{name}_sum / {count})"
    deviation = f"sqrt(greatest(p.{name}_squares / {count} - power({mean}, 2), 0))"
    return f"((f.{name} - {mean}) / coalesce(nullif({deviation}, 0), 1))::FLOAT AS {name}_scaled"


def transform_features(db, fit_through, start, end, *, require_target=False):
    scaled = ",\n".join(scaled_expression(name) for name in SCALED_FEATURES)
    global_mean = "p.target_sum::DOUBLE / nullif(p.target_count, 0)"
    encodings = ",\n".join(
        f"""((coalesce({name}.target_sum, 0) + {SMOOTHING_OBSERVATIONS} * ({global_mean}))
             / (coalesce({name}.target_count, 0) + {SMOOTHING_OBSERVATIONS}))::FLOAT AS {name}_target_mean"""
        for name in ("item", "store")
    )
    target_filter = "AND units_sold IS NOT NULL" if require_target else ""
    return db.sql(f"""
        WITH dated AS (
            SELECT *, date - {FORECAST_LEAD} AS forecast_cutoff,
                   least(date - {FORECAST_LEAD}, ?::DATE) AS preprocessing_cutoff
            FROM features
            WHERE date BETWEEN ? AND ? {target_filter}
        )
        SELECT f.*, coalesce(ic.code, -1) AS item_code, coalesce(sc.code, -1) AS store_code,
               0::UTINYINT AS category_code,
               {encodings}, {scaled}
        FROM dated AS f
        LEFT JOIN preprocessing_history AS p ON p.date = f.preprocessing_cutoff
        LEFT JOIN item_history AS item ON item.item_id = f.item_id AND item.date = f.preprocessing_cutoff
        LEFT JOIN store_history AS store ON store.store_id = f.store_id AND store.date = f.preprocessing_cutoff
        LEFT JOIN item_codes AS ic ON ic.item_id = f.item_id AND ic.first_seen <= f.preprocessing_cutoff
        LEFT JOIN store_codes AS sc ON sc.store_id = f.store_id AND sc.first_seen <= f.preprocessing_cutoff
        ORDER BY f.series_id, f.date
    """, params=[fit_through, start, end])


def verify_partition(db, file, start, end, expected_rows, fit_through):
    result = db.execute(f"""
        SELECT count(*), count(DISTINCT (series_id, date)), min(date), max(date),
               count(*) FILTER (
                   WHERE forecast_cutoff IS DISTINCT FROM date - {FORECAST_LEAD}
                      OR preprocessing_cutoff IS DISTINCT FROM least(forecast_cutoff, ?::DATE)
               )
        FROM read_parquet(?)
    """, [fit_through, str(file)]).fetchall()[0]
    if result != (expected_rows, expected_rows, start, end, 0):
        raise ValueError(f"Unexpected rows, coverage or cutoffs in {file.name}: {result}")


def main():
    parser = argparse.ArgumentParser(description="Build 14-day-safe M5 development features.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR,
                        help="Directory containing manifest.json and development partitions.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    split_dir = args.split_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    split = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    development = split["development"]
    fit_through = date.fromisoformat(split["first_validation_cutoff"])
    train_start = date.fromisoformat(development["train"]["start_date"])
    validation_start = date.fromisoformat(development["validation"]["start_date"])
    validation_end = date.fromisoformat(development["validation"]["end_date"])
    if (validation_start - fit_through).days != FORECAST_LEAD:
        raise ValueError("Preprocessing fit cutoff must precede the first validation date by 14 days")

    partitions = (
        ("train", train_start, fit_through, split["first_validation_fit_rows"]),
        ("validation", validation_start, validation_end, development["validation"]["rows"]),
    )
    selected = json.loads(SELECTION.read_text())["selected_features"]
    with TemporaryDirectory(prefix=".m5-features-", dir=output.parent) as temp_dir, duckdb.connect(
        config={"threads": 4, "memory_limit": "2GB", "temp_directory": str(Path(temp_dir) / "spill")}
    ) as db:
        staged = Path(temp_dir) / "features"
        staged.mkdir()
        db.read_parquet([str(split_dir / file) for file in (TRAIN_FILE, VALIDATION_FILE)]).project(
            f"""series_id, item_id, store_id, date, snap_CA,
                CASE WHEN {VALID_SALES} THEN units_sold END AS units_sold"""
        ).create_view("development")
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        fit_preprocessing(db, fit_through)

        published_partitions = {}
        for name, start, end, rows in partitions:
            file = staged / f"{name}.parquet"
            features = transform_features(db, fit_through, start, end, require_target=True)
            features.write_parquet(str(file), compression="zstd")
            verify_partition(db, file, start, end, rows, fit_through)
            published_partitions[name] = {"file": file.name, "start_date": start, "end_date": end, "rows": rows}

        columns = db.read_parquet(str(staged / "train.parquet")).columns
        if set(selected) - set(columns):
            raise ValueError("A previously selected predictor is missing from the engineered tables")
        manifest = {
            "forecast_lead_days": FORECAST_LEAD,
            "preprocessing_fit_through": fit_through,
            "target_encoding_smoothing_observations": SMOOTHING_OBSERVATIONS,
            "partitions": published_partitions,
            "keys_and_target": KEYS_AND_TARGET,
            "selected_predictors": selected,
            "additional_predictor_candidates": [name for name in columns if name not in (*KEYS_AND_TARGET, *selected)],
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        staged.rename(output)

    print(f"Saved {partitions[0][3]:,} training and {partitions[1][3]:,} validation feature rows in {output}")


if __name__ == "__main__":
    main()
