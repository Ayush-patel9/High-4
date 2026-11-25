import argparse
import hashlib
import os
import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import duckdb

from clean_m5 import DATA_DIR, SOURCE as FLAT_SUBSET


RAW_FILENAME = "m5_1D_autogluon.parquet"
SOURCE_URL = (
    "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/"
    "c1ac4ab07c90fed2da7c54d320ee9ded72a74dfe/m5/1D/train-00000-of-00001.parquet"
)
SOURCE_SHA256 = "69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599"
DAILY_COLUMNS = (
    "snap_CA", "snap_TX", "snap_WI", "sell_price",
    "event_Cultural", "event_National", "event_Religious", "event_Sporting",
)


def verify_source(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"M5 source checksum differs from the pinned AutoGluon release: {path}")


def prepare_source(destination, staged):
    if destination.exists():
        verify_source(destination)
        return
    print("Downloading the pinned AutoGluon M5 daily release", flush=True)
    with urlopen(SOURCE_URL, timeout=60) as response, staged.open("wb") as download:
        shutil.copyfileobj(response, download)
    verify_source(staged)
    os.link(staged, destination)


def flatten_subset(source, staged):
    with duckdb.connect(config={"threads": 4}) as db:
        db.read_parquet(str(source)).filter("state_id = 'CA' AND dept_id = 'FOODS_3'").create_view("retail")
        mismatches = " OR ".join(
            f"len({name}) IS DISTINCT FROM len(timestamp)" for name in ("target", *DAILY_COLUMNS)
        )
        invalid_series = db.execute(f"""
            SELECT count(*) FROM retail WHERE timestamp IS NULL OR {mismatches}
        """).fetchall()[0][0]
        if invalid_series:
            raise ValueError(f"{invalid_series} source series have misaligned daily arrays")

        daily = ", ".join(f"unnest({name}) AS {name}" for name in DAILY_COLUMNS)
        db.execute(f"""
            CREATE TEMP VIEW expanded AS
            SELECT id, item_id, store_id, state_id, dept_id, cat_id,
                   unnest(timestamp)::DATE AS date, unnest(target) AS sales,
                   {daily}
            FROM retail
        """)
        quality = db.execute("""
            SELECT count(*), count(DISTINCT (item_id, store_id, date)),
                   count(DISTINCT item_id), count(DISTINCT store_id), min(date), max(date),
                   count(*) FILTER (WHERE sales IS NULL OR NOT isfinite(sales)
                                      OR sales < 0 OR sales != trunc(sales))
            FROM expanded WHERE date >= DATE '2012-01-01'
        """).fetchall()[0]
        expected = (4_548_856, 4_548_856, 823, 4, date(2012, 1, 1), date(2016, 6, 19), 0)
        if quality != expected:
            raise ValueError(f"Unexpected California FOODS_3 coverage or labels: {quality}")

        db.sql(f"""
            SELECT id, item_id, store_id, state_id, dept_id, cat_id, date,
                   sales::INTEGER AS units_sold, {", ".join(DAILY_COLUMNS)}
            FROM expanded WHERE date >= DATE '2012-01-01'
            ORDER BY store_id, item_id, date
        """).write_parquet(str(staged), compression="zstd")


def main():
    parser = argparse.ArgumentParser(description="Download and flatten the verified California M5 subset.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    data_dir = parser.parse_args().data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = data_dir / RAW_FILENAME
    subset = data_dir / FLAT_SUBSET.name
    if subset.exists():
        parser.error(f"Output already exists: {subset}")

    with TemporaryDirectory(prefix=".m5-prepare-", dir=data_dir) as work:
        staged = Path(work)
        prepare_source(raw, staged / raw.name)
        flatten_subset(raw, staged / subset.name)
        os.link(staged / subset.name, subset)

    print(f"Saved 4,548,856 daily M5 rows to {subset}")


if __name__ == "__main__":
    main()
