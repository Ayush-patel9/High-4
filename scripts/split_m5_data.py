import argparse
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA_DIR / "m5_1D_ca_foods_3_clean.parquet"
SPLIT_DIR = DATA_DIR / "splits"
TRAIN_FILE = Path("development/train.parquet")
VALIDATION_FILE = Path("development/validation.parquet")
TEST_FILE = Path("holdout/test.parquet")
DEVELOPMENT_FILES = [str(SPLIT_DIR / path) for path in (TRAIN_FILE, VALIDATION_FILE)]
MANIFEST = SPLIT_DIR / "manifest.json"
VALIDATION_DAYS = 42
FORECAST_LEAD = 14
VALID_SALES = "isfinite(units_sold) AND units_sold >= 0 AND units_sold = trunc(units_sold)"


def records(db, query, params=None):
    result = db.execute(query, params)
    fields = [column[0] for column in result.description]
    return [dict(zip(fields, row)) for row in result.fetchall()]


def partition_summary(db, path):
    return records(db, """
        SELECT min(date) AS start_date, max(date) AS end_date, count(DISTINCT date) AS days,
               count(*) AS rows, count(DISTINCT series_id) AS series
        FROM read_parquet(?)
    """, [str(path)])[0]


def main():
    parser = argparse.ArgumentParser(description="Create chronological development and holdout files for M5.")
    parser.add_argument("--output-dir", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    with TemporaryDirectory(prefix=".m5-splits-", dir=output.parent) as temp_dir, duckdb.connect(
        config={"threads": 4}
    ) as db:
        staged = Path(temp_dir) / "splits"
        (staged / TRAIN_FILE.parent).mkdir(parents=True)
        (staged / TEST_FILE.parent).mkdir()
        db.read_parquet(str(SOURCE)).create_view("daily_sales")
        timeline = partition_summary(db, SOURCE)
        timeline.update(records(db, """
            SELECT count(DISTINCT item_id) AS items, count(DISTINCT store_id) AS stores
            FROM daily_sales
        """)[0])
        start = timeline["start_date"]
        end = timeline["end_date"]
        days = timeline["days"]
        if start is None or days != (end - start).days + 1:
            raise ValueError("Expected a nonempty, continuous daily dataset timeline")

        test_days = round(0.10 * days)
        test_start = end - timedelta(days=test_days - 1)
        validation_start = test_start - timedelta(days=VALIDATION_DAYS)
        first_validation_cutoff = validation_start - timedelta(days=FORECAST_LEAD)
        if first_validation_cutoff < start:
            raise ValueError("The chosen validation and holdout lengths leave no training history")

        dates = {"validation_start": validation_start, "test_start": test_start}
        db.sql("""
            SELECT * FROM daily_sales WHERE date < ?
            ORDER BY store_id, item_id, date
        """, params=[validation_start]).write_parquet(str(staged / TRAIN_FILE), compression="zstd")
        db.sql("""
            SELECT * FROM daily_sales WHERE date >= $validation_start AND date < $test_start
            ORDER BY store_id, item_id, date
        """, params=dates).write_parquet(str(staged / VALIDATION_FILE), compression="zstd")
        db.sql(f"""
            WITH valid_development_series AS (
                SELECT DISTINCT series_id FROM daily_sales
                WHERE date < ? AND ({VALID_SALES})
            )
            SELECT s.*, d.series_id IS NOT NULL AS has_valid_development_observation,
                   d.series_id IS NOT NULL AND coalesce(({VALID_SALES}), false) AS evaluation_eligible
            FROM daily_sales AS s
            LEFT JOIN valid_development_series AS d USING (series_id)
            WHERE s.date >= ?
            ORDER BY s.store_id, s.item_id, s.date
        """, params=[test_start, test_start]).write_parquet(str(staged / TEST_FILE), compression="zstd")

        train = partition_summary(db, staged / TRAIN_FILE)
        validation = partition_summary(db, staged / VALIDATION_FILE)
        test = partition_summary(db, staged / TEST_FILE)
        if (
            train["start_date"] != start
            or train["end_date"] != validation_start - timedelta(days=1)
            or validation["start_date"] != validation_start
            or validation["end_date"] != test_start - timedelta(days=1)
            or test["start_date"] != test_start
            or test["end_date"] != end
            or validation["days"] != VALIDATION_DAYS
            or test["days"] != test_days
            or train["rows"] + validation["rows"] + test["rows"] != timeline["rows"]
        ):
            raise ValueError("Published partitions must cover every source row in chronological order")

        db.read_parquet(str(staged / TEST_FILE)).create_view("final_holdout")
        holdout = records(db, f"""
            SELECT count(*) FILTER (WHERE evaluation_eligible) AS eligible_rows,
                   count(*) FILTER (WHERE NOT coalesce(({VALID_SALES}), false)) AS invalid_target_rows,
                   count(DISTINCT series_id) FILTER (WHERE NOT has_valid_development_observation)
                       AS excluded_series
            FROM final_holdout
        """)[0]
        holdout.update({
            "file": TEST_FILE.as_posix(),
            "start_date": test_start,
            "end_date": end,
            "days": test_days,
            "first_cutoff": test_start - timedelta(days=FORECAST_LEAD),
            "dated_rows": test["rows"],
            "series": test["series"],
            "exclusions": records(db, """
                SELECT series_id, min(date) AS first_test_date, count(*) AS excluded_rows,
                       'no_valid_development_observation' AS reason
                FROM final_holdout
                WHERE NOT has_valid_development_observation
                GROUP BY series_id
                ORDER BY series_id
            """),
        })
        first_validation_fit_rows = records(db, f"""
            SELECT count(*) AS rows FROM read_parquet(?)
            WHERE date <= ? AND ({VALID_SALES})
        """, [str(staged / TRAIN_FILE), first_validation_cutoff])[0]["rows"]

        manifest = {
            "timeline": timeline,
            "development": {
                "start_date": start,
                "end_date": validation["end_date"],
                "days": days - test_days,
                "rows": train["rows"] + validation["rows"],
                "train": {**train, "file": TRAIN_FILE.as_posix()},
                "validation": {**validation, "file": VALIDATION_FILE.as_posix()},
            },
            "forecast_lead_days": FORECAST_LEAD,
            "first_validation_cutoff": first_validation_cutoff,
            "first_validation_fit_rows": first_validation_fit_rows,
            "holdout": holdout,
        }
        (staged / MANIFEST.name).write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        staged.rename(output)

    print(f"Saved {train['rows']:,} training and {validation['rows']:,} validation rows in {output}.")
    print(f"Isolated {test['rows']:,} holdout rows with {holdout['eligible_rows']:,} eligible for final scoring.")


if __name__ == "__main__":
    main()
