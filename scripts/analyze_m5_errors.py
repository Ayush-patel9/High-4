"""Compare forecasts on the latest development validation block."""

import argparse
import csv
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb

from split_m5_data import DATA_DIR, FORECAST_LEAD, SPLIT_DIR, TRAIN_FILE


MODEL_DIR = DATA_DIR.parent / "models" / "m5_phase7"


def analyze(db, spec):
    start = date.fromisoformat(spec["validation_start"])
    end = date.fromisoformat(spec["validation_end"])
    cutoff = start - timedelta(days=FORECAST_LEAD)
    if end > date(2016, 1, 8) or cutoff.isoformat() != spec["fit_through"]:
        raise ValueError("Expected a development validation window and its first forecast cutoff")
    count, unique_keys, invalid = db.execute("""
        SELECT count(*), count(DISTINCT (series_id, date)), count(*) FILTER (WHERE
            series_id IS NULL OR date IS NULL OR date NOT BETWEEN ? AND ?
            OR forecast_cutoff IS DISTINCT FROM date - INTERVAL 14 DAY
            OR units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold < 0
            OR units_sold != trunc(units_sold)
            OR y_hat IS NULL OR NOT isfinite(y_hat) OR y_hat < 0
            OR y_hat_moving_average IS NULL OR NOT isfinite(y_hat_moving_average)
            OR y_hat_moving_average < 0)
        FROM predictions
    """, [start, end]).fetchall()[0]
    if invalid or count != unique_keys or count != spec["validation_rows"]:
        raise ValueError("Invalid or incomplete validation predictions")

    db.execute("""
        CREATE TEMP TABLE cohorts AS
        WITH history AS (
            SELECT series_id, store_id, item_id, count(*) AS days, sum(units_sold) AS units,
                   avg((units_sold = 0)::INT) AS zero_rate
            FROM training WHERE date <= ? AND units_sold IS NOT NULL
            GROUP BY series_id, store_id, item_id
        ), product_volume AS (
            SELECT *, sum(units) OVER product / sum(days) OVER product AS daily_units
            FROM history WINDOW product AS (PARTITION BY item_id)
        )
        SELECT series_id, store_id,
               CASE WHEN daily_units < 1 THEN '<1' WHEN daily_units < 5 THEN '1 to <5'
                    ELSE '5+' END AS product_volume,
               CASE WHEN zero_rate < 0.25 THEN '<25%' WHEN zero_rate < 0.75 THEN '25 to <75%'
                    ELSE '75%+' END AS zero_frequency
        FROM product_volume
    """, [cutoff])
    db.execute("""
        CREATE TEMP TABLE scored AS
        SELECT p.*, c.store_id, c.product_volume, c.zero_frequency
        FROM predictions p LEFT JOIN cohorts c USING (series_id)
    """)
    joined, matched = db.execute("SELECT count(*), count(store_id) FROM scored").fetchall()[0]
    if joined != count or matched != count:
        raise ValueError("Every validation series needs one training profile through the cutoff")

    result = db.sql("""
        WITH errors AS (
            SELECT axis, cohort, model, units_sold, forecast::DOUBLE - units_sold AS error
            FROM scored, LATERAL (VALUES ('overall', 'all'), ('store', store_id),
                ('product_volume', product_volume), ('zero_frequency', zero_frequency)) g(axis, cohort),
                LATERAL (VALUES ('lightgbm', y_hat), ('moving_average', y_hat_moving_average)) m(model, forecast)
        ), totals AS (
            SELECT axis, cohort, model, count(*) AS rows, sum(units_sold)::BIGINT AS actual_units,
                   sum(abs(error)) AS absolute_error, sum(error) AS signed_error
            FROM errors GROUP BY axis, cohort, model
        )
        SELECT *, absolute_error / nullif(actual_units, 0) AS wape,
               absolute_error / nullif(sum(absolute_error) OVER (PARTITION BY axis, model), 0)
                   AS share_of_model_error
        FROM totals ORDER BY axis, model, absolute_error DESC, cohort
    """)
    rows = [dict(zip(result.columns, values)) for values in result.fetchall()]
    for row in rows:
        if row["axis"] == "overall":
            expected = spec["forecast_comparison"][row["model"]]
            if row["actual_units"] != expected["actual_units"] or not math.isclose(
                row["absolute_error"], expected["absolute_error"], rel_tol=1e-6, abs_tol=1e-6
            ):
                raise ValueError("Forecast totals differ from the companion validation report")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--train", type=Path, default=SPLIT_DIR / TRAIN_FILE)
    args = parser.parse_args()
    predictions = args.model_dir / "validation_predictions.parquet"
    report = args.model_dir / "validation_report.json"
    for path in (args.train, predictions, report):
        if not path.is_file():
            parser.error(f"Missing development artifact: {path}")
    spec = json.loads(report.read_text())["latest_development_validation"]
    with duckdb.connect() as db:
        db.read_parquet(str(args.train)).create_view("training")
        db.read_parquet(str(predictions)).create_view("predictions")
        rows = analyze(db, spec)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
