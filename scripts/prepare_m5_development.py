"""Bootstrap development only; never materialize or summarize holdout labels.

The upstream parquet stores entire series in arrays, so downloading/decoding it
necessarily transports holdout bytes. Slice arrays before expanding daily rows.
For strict physical separation, obtain development partitions from a custodian.
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from prepare_m5_subset import DATA_DIR, RAW_FILENAME, prepare_source
from split_m5_data import VALIDATION_DAYS, FORECAST_LEAD, partition_summary


EXPERIMENT_SPLIT_DIR = DATA_DIR / "m5_experiment_splits"


def expand_development(db, source):
    db.read_parquet(str(source)).filter("state_id = 'CA' AND dept_id = 'FOODS_3'").create_view("raw")
    if db.sql("SELECT count(*) FROM raw WHERE len(timestamp) IS DISTINCT FROM len(sell_price)").fetchall()[0][0]:
        raise ValueError("Source price arrays are not aligned to the daily timestamps")
    # Dates alone define the protocol; no target statistics enter the split.
    end = db.sql("SELECT max(list_max(timestamp))::DATE FROM raw").fetchall()[0][0]
    start = date(2012, 1, 1)
    days = (end - start).days + 1
    n_test = round(0.1 * days)
    test_start = end - timedelta(days=n_test - 1)
    db.execute("""
        CREATE TEMP TABLE development AS
        WITH bounded AS (
            SELECT *, len(list_filter(timestamp, lambda t: t < ?::DATE)) AS n
            FROM raw
        ), expanded AS (
            SELECT id AS series_id, item_id, store_id,
                   unnest(list_slice(timestamp, 1, n))::DATE AS date,
                   unnest(list_slice(target, 1, n)) AS units_sold,
                   unnest(list_slice(snap_CA, 1, n)) AS snap_CA,
                   unnest(list_slice(sell_price, 1, n)) AS sell_price_observed
            FROM bounded WHERE n > 0
        )
        SELECT * FROM expanded WHERE date >= ?
    """, [test_start, start])
    return start, end, n_test, test_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT_SPLIT_DIR,
                        help="Development-only output directory; no holdout partition is created")
    output_dir = parser.parse_args().output_dir.resolve()
    if output_dir.exists():
        raise ValueError(f"Refusing to replace {output_dir}")
    DATA_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA_DIR) as work, duckdb.connect(config={"threads": 4}) as db:
        work = Path(work)
        source = DATA_DIR / RAW_FILENAME
        prepare_source(source, work / RAW_FILENAME)
        start, end, n_test, test_start = expand_development(db, source)
        invalid = db.sql("""SELECT count(*) FROM development WHERE units_sold IS NULL
            OR NOT isfinite(units_sold) OR units_sold < 0 OR units_sold != trunc(units_sold)""").fetchall()[0][0]
        if invalid:
            raise ValueError("Invalid development targets require an explicit cleaning decision")
        validation_start = test_start - timedelta(days=VALIDATION_DAYS)
        cutoff = validation_start - timedelta(days=FORECAST_LEAD)
        staged = work / "splits"
        (staged / "development").mkdir(parents=True)
        partitions = {}
        for role, lower, upper in (("train", start, validation_start), ("validation", validation_start, test_start)):
            path = staged / "development" / f"{role}.parquet"
            db.sql("SELECT * FROM development WHERE date >= ? AND date < ? ORDER BY series_id, date",
                   params=[lower, upper]).write_parquet(str(path), compression="zstd")
            partitions[role] = partition_summary(db, path)
        manifest = {
            "development": partitions, "forecast_lead_days": FORECAST_LEAD,
            "first_validation_cutoff": cutoff,
            "first_validation_fit_rows": db.sql("SELECT count(*) FROM development WHERE date <= ?", params=[cutoff]).fetchall()[0][0],
            "holdout": {"start_date": test_start, "end_date": end, "days": n_test,
                        "status": "not materialized or scored"},
            "price_feature_audit": (
                "sell_price_observed is a realized weekly price, not a verified future plan. "
                "Model features must use completed price history ending at least 21 days before the target."
            ),
            "timeline": {"start_date": start, "end_date": end, "days": (end-start).days+1},
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        staged.rename(output_dir)
        print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
