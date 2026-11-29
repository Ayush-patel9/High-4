"""Create development-only M5 and Favorita panels without materializing holdout labels."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


ROOT = Path(__file__).resolve().parents[1]
M5_SPLITS = ROOT / "data" / "splits" / "development"
M5_MANIFEST = ROOT / "data" / "splits" / "manifest.json"
FAVORITA_SOURCE = ROOT / "data" / "favorita_stores_1D_autogluon.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "fev_daily_development"
VALIDATION_DAYS = 42
FORECAST_LEAD = 14


def row_summary(db, source, name):
    return db.sql(f"SELECT count(*), count(DISTINCT series_id), min(date)::DATE, max(date)::DATE "
                   f"FROM {source}").fetchall()[0]


def prepare_m5(db, out):
    manifest = json.loads(M5_MANIFEST.read_text(encoding="utf-8"))
    validation = manifest["development"]["validation"]
    validation_start = date.fromisoformat(validation["start_date"])
    validation_end = date.fromisoformat(validation["end_date"])
    cutoff = validation_start - timedelta(days=FORECAST_LEAD)
    db.read_parquet([str(M5_SPLITS / "train.parquet"), str(M5_SPLITS / "validation.parquet")]).create_view("m5_dev")
    db.sql("""
        SELECT series_id, store_id, date::DATE AS date, units_sold::DOUBLE AS units_sold
        FROM m5_dev WHERE date <= ? ORDER BY series_id, date
    """, params=[validation_end]).write_parquet(str(out / "m5_panel.parquet"), compression="zstd")
    panel = row_summary(db, "read_parquet('" + str(out / "m5_panel.parquet").replace("\\", "/") + "')", "m5")
    return {"name": "m5", "config": "m5_1D", "panel_file": "m5_panel.parquet",
            "panel_rows": panel[0], "series": panel[1], "source_start": str(panel[2]),
            "source_end": str(panel[3]), "training_cutoff": str(cutoff),
            "validation_start": str(validation_start), "validation_end": str(validation_end),
            "reserved_holdout_start": manifest["holdout"]["start_date"],
            "reserved_holdout_materialized": False, "holdout_accessed": False}


def prepare_favorita(db, out):
    if not FAVORITA_SOURCE.exists():
        raise FileNotFoundError(f"Fetch the daily FEV source first: {FAVORITA_SOURCE}")
    # Read the timestamp vectors only to place the chronological windows. No target
    # values at or after the reserved holdout start are queried or expanded.
    date_stats = db.sql("""
        SELECT min(list_extract(timestamp, 1))::DATE,
               max(list_extract(timestamp, list_count(timestamp)))::DATE,
               min(list_count(timestamp)), max(list_count(timestamp)), count(*)
        FROM read_parquet(?)
    """, params=[str(FAVORITA_SOURCE)]).fetchall()[0]
    start, end, min_length, max_length, series = date_stats
    if min_length != max_length or not start or not end:
        raise ValueError("Favorita daily series must have a shared, continuous timestamp length")
    total_days = (end - start).days + 1
    holdout_days = round(0.10 * total_days)
    holdout_start = end - timedelta(days=holdout_days - 1)
    validation_end = holdout_start - timedelta(days=1)
    validation_start = validation_end - timedelta(days=VALIDATION_DAYS - 1)
    cutoff = validation_start - timedelta(days=FORECAST_LEAD)
    # Expand only the development timeline through validation_end. The reserved
    # final 10% of dates is not written to any local panel or prediction file.
    db.sql("""
        SELECT id AS series_id, cast(store_nbr AS VARCHAR) AS store_id,
               list_extract(timestamp, idx)::DATE AS date,
               list_extract(sales, idx)::DOUBLE AS units_sold
        FROM read_parquet(?)
        CROSS JOIN UNNEST(range(1, list_count(timestamp) + 1)) AS t(idx)
        WHERE list_extract(timestamp, idx)::DATE <= ?
        ORDER BY series_id, date
    """, params=[str(FAVORITA_SOURCE), validation_end]).write_parquet(
        str(out / "favorita_panel.parquet"), compression="zstd")
    panel = row_summary(db, "read_parquet('" + str(out / "favorita_panel.parquet").replace("\\", "/") + "')", "favorita")
    return {"name": "favorita", "config": "favorita_stores_1D", "panel_file": "favorita_panel.parquet",
            "panel_rows": panel[0], "series": panel[1], "source_start": str(start),
            "source_end": str(end), "training_cutoff": str(cutoff),
            "validation_start": str(validation_start), "validation_end": str(validation_end),
            "reserved_holdout_start": str(holdout_start), "reserved_holdout_days": holdout_days,
            "reserved_holdout_materialized": False, "holdout_accessed": False,
            "dynamic_covariates_excluded": ["onpromotion", "oil_price", "holiday"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory to preserve existing development splits: {output}")
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix="fev-daily-dev-") as temp, duckdb.connect(
            config={"threads": 4, "memory_limit": "2GB", "temp_directory": temp}) as db:
        datasets = [prepare_m5(db, output), prepare_favorita(db, output)]
        for spec in datasets:
            db.read_parquet(str(output / spec["panel_file"])).create_view(spec["name"] + "_panel_check")
            count, first, last, invalid = db.sql(f"""
                SELECT count(*), min(date)::DATE, max(date)::DATE,
                       count(*) FILTER (WHERE date > DATE '{spec['validation_end']}'
                                           OR date >= DATE '{spec['reserved_holdout_start']}')
                FROM {spec['name']}_panel_check
            """).fetchall()[0]
            if count != spec["panel_rows"] or str(last) != spec["validation_end"] or invalid:
                raise ValueError(f"Unexpected or holdout-containing {spec['name']} development panel")
        (output / "manifest.json").write_text(json.dumps({
            "forecast_lead_days": FORECAST_LEAD, "validation_days": VALIDATION_DAYS,
            "holdout_materialized": False, "holdout_accessed": False,
            "protocol": "For each dataset reserve the last 10% of days; validate on the preceding 42 days; fit labels only through validation start minus 14 days.",
            "datasets": {row["name"]: row for row in datasets},
        }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved development-only M5 and Favorita panels under {output}")


if __name__ == "__main__":
    main()
