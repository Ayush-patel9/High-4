import argparse
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA_DIR / "m5_1D_ca_foods_3_2012_onward.parquet"
CLEANED = DATA_DIR / "m5_1D_ca_foods_3_clean.parquet"
TEST_START = date(2016, 1, 9)


def main():
    parser = argparse.ArgumentParser(description="Clean and verify the California M5 project subset.")
    parser.add_argument("--output", type=Path, default=CLEANED)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")

    with duckdb.connect(config={"threads": 4}) as db:
        db.read_parquet(str(SOURCE)).create_view("source_daily")
        out_of_scope = db.execute("""
            SELECT count(*)
            FROM source_daily
            WHERE state_id IS DISTINCT FROM 'CA'
               OR dept_id IS DISTINCT FROM 'FOODS_3'
               OR cat_id IS DISTINCT FROM 'FOODS'
               OR store_id NOT IN ('CA_1', 'CA_2', 'CA_3', 'CA_4')
        """).fetchall()[0][0]
        if out_of_scope:
            raise ValueError(f"Source contains {out_of_scope:,} rows outside the project scope")

        daily_sales = db.sql("""
            SELECT id AS series_id, item_id, store_id, date, units_sold,
                   snap_CA, event_Cultural, event_National, event_Religious, event_Sporting,
                   sell_price AS sell_price_observed
            FROM source_daily
            ORDER BY store_id, item_id, date
        """)

        with TemporaryDirectory(prefix=".m5-clean-", dir=output.parent) as temp_dir:
            staged = Path(temp_dir) / output.name
            daily_sales.write_parquet(str(staged), compression="zstd")
            db.read_parquet(str(staged)).create_view("cleaned_daily")

            summary = db.execute("""
                SELECT count(*), count(DISTINCT (item_id, store_id, date)),
                       count(DISTINCT series_id), count(DISTINCT item_id), count(DISTINCT store_id),
                       min(date), max(date),
                       count(*) FILTER (
                           WHERE item_id IS NULL OR store_id IS NULL OR date IS NULL
                              OR series_id IS DISTINCT FROM item_id || '_' || store_id
                              OR units_sold IS NULL OR NOT isfinite(units_sold)
                              OR units_sold < 0 OR units_sold != trunc(units_sold)
                       )
                FROM cleaned_daily
            """).fetchall()[0]
            expected = (4_548_856, 4_548_856, 3_292, 823, 4, date(2012, 1, 1), date(2016, 6, 19), 0)
            if summary != expected:
                raise ValueError(f"Unexpected row, key, coverage or sales validation results: {summary}")

            coverage = db.execute("""
                WITH series AS (
                    SELECT min(date) AS first_date, max(date) AS last_date,
                           count(*) AS rows,
                           count(*) FILTER (WHERE date < $start) AS development_rows,
                           count(*) FILTER (WHERE date >= $start) AS test_rows
                    FROM cleaned_daily
                    GROUP BY series_id
                )
                SELECT count(*) FILTER (WHERE date_diff('day', first_date, last_date) + 1 != rows),
                       count(*) FILTER (WHERE development_rows = 0),
                       sum(test_rows) FILTER (WHERE development_rows > 0)
                FROM series
            """, {"start": TEST_START}).fetchall()[0]
            if coverage != (0, 5, 535_781):
                raise ValueError(f"Unexpected gaps or holdout coverage: {coverage}")

            os.link(staged, output)

    print(f"Saved {summary[0]:,} daily rows to {output}")
    print(f"Verified {coverage[2]:,} eligible test rows and {coverage[1]} test-only series.")


if __name__ == "__main__":
    main()
