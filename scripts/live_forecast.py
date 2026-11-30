"""Run the saved retail forecasting models on a user's daily sales history."""

import csv
import hashlib
import io
import json
import math
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

import duckdb
import lightgbm
import numpy as np

from m5_feature_sql import COMMON_FEATURES, build_common_feature_table
from m5_metrics import stock_quantity
from split_m5_data import FORECAST_LEAD

ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST_BYTES = 128 * 1024
DATASETS = ("m5", "favorita")
RECENT_WINDOW = 56
MAX_SALES = float(np.finfo(np.float32).max)


class ForecastInputError(ValueError):
    """An input problem that the person using the forecast can fix."""


def calendar_date(value, label):
    try:
        day = date.fromisoformat(value)
        if day.isoformat() != value:
            raise ValueError
    except (TypeError, ValueError):
        raise ForecastInputError(f"{label} must use YYYY-MM-DD.") from None
    return day


def read_history(raw_csv, dataset, cutoff):
    if not isinstance(raw_csv, str) or not raw_csv.strip():
        raise ForecastInputError("Paste or upload daily sales for one store and product.")
    if len(raw_csv) > MAX_REQUEST_BYTES:
        raise ForecastInputError("The sales file is too large. Use one product or family at one store.")
    history = {}
    first = True
    rows = csv.reader(io.StringIO(raw_csv.lstrip("\ufeff")), skipinitialspace=True, strict=True)
    try:
        for fields in rows:
            fields = [field.strip() for field in fields]
            if not any(fields):
                continue
            line = rows.line_num
            if first and len(fields) == 2 and [field.lower() for field in fields] in (
                ["date", "sales"], ["date", "units_sold"],
            ):
                first = False
                continue
            first = False
            if len(fields) != 2:
                raise ForecastInputError(f"Line {line} needs a date and a sales number, separated by a comma.")
            day = calendar_date(fields[0], f"The date on line {line}")
            if day > cutoff:
                raise ForecastInputError(f"Line {line} is after {cutoff}. Use sales from that date or earlier.")
            if day in history:
                raise ForecastInputError(f"Line {line} repeats {day}. Enter one sales number per day.")
            try:
                units = float(fields[1])
            except ValueError:
                units = math.nan
            if not math.isfinite(units) or not 0 <= units <= MAX_SALES:
                raise ForecastInputError(f"Sales on line {line} must be a nonnegative number.")
            if dataset == "m5" and not units.is_integer():
                raise ForecastInputError(f"Use whole units for Walmart sales (line {line}).")
            history[day] = units
    except csv.Error:
        raise ForecastInputError(f"Check the CSV format near line {rows.line_num}.") from None
    if not any(cutoff - timedelta(days=RECENT_WINDOW - 1) <= day <= cutoff for day in history):
        raise ForecastInputError(f"Enter at least one sales day in the 56 days ending {cutoff}.")
    return history


def feature_row(history, target):
    """Compute the same dated windows used to fit the released models."""
    oldest = target - timedelta(days=364)
    cutoff = target - timedelta(days=FORECAST_LEAD)
    available = [(day, sales) for day, sales in history.items() if oldest <= day <= cutoff]
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("""
            CREATE TEMP TABLE observations (date DATE, units_sold DOUBLE);
            CREATE TEMP VIEW development AS
                SELECT 'input' AS series_id, date, units_sold FROM observations
        """)
        db.executemany("INSERT INTO observations VALUES (?, ?)", [*available, (target, None)])
        build_common_feature_table(db)
        values = db.execute(
            "SELECT " + ", ".join(COMMON_FEATURES) + " FROM features WHERE date = ?", [target],
        ).fetchone()
    return np.asarray([[value if value is not None else -1 for value in values]], dtype=np.float32)


class ForecastService:
    def __init__(self, root=ROOT):
        # Load only native text artifacts, from fixed paths and with the recorded hashes.
        report = json.loads((root / "reports/final_comparison.json").read_text(encoding="utf-8"))
        if tuple(report["features"]) != COMMON_FEATURES or report["forecast_lead_days"] != FORECAST_LEAD:
            raise RuntimeError("The saved model report and live feature definitions disagree.")
        self.models = {}
        self.model_lock = Lock()
        for dataset in DATASETS:
            filename = f"{dataset}_lightgbm_l1.txt"
            metadata = report["datasets"][dataset]["models"]["lightgbm_l1"]
            with ZipFile(root / f"models/final/{dataset}_models.zip") as archive:
                text = archive.read(filename)
            if metadata["artifact"] != filename or hashlib.sha256(text).hexdigest() != metadata["artifact_sha256"]:
                raise RuntimeError(f"The saved {dataset} model does not match the recorded checksum.")
            model = lightgbm.Booster(model_str=text.decode("utf-8"))
            if tuple(model.feature_name()) != COMMON_FEATURES:
                raise RuntimeError(f"The saved {dataset} model expects different features.")
            self.models[dataset] = model

    def forecast(self, payload):
        if not isinstance(payload, dict):
            raise ForecastInputError("Send a forecast date, a model choice and daily sales.")
        dataset = payload.get("dataset")
        if dataset not in DATASETS:
            raise ForecastInputError("Choose Walmart M5 or Favorita.")
        target = calendar_date(payload.get("forecast_date"), "The forecast date")
        if target.year < 1901:
            raise ForecastInputError("Choose a forecast date in 1901 or later.")
        cutoff = target - timedelta(days=FORECAST_LEAD)
        history = read_history(payload.get("sales_csv"), dataset, cutoff)
        inputs = feature_row(history, target)
        with self.model_lock:
            value = float(self.models[dataset].predict(inputs, num_threads=1)[0])
        if not math.isfinite(value):
            raise RuntimeError("The saved model returned a nonfinite forecast.")
        forecast = max(0.0, value)
        quantity = int(stock_quantity([forecast], rounding="nearest")[0]) if dataset == "m5" else forecast
        return {
            "dataset": dataset,
            "model": "LightGBM",
            "forecast_date": target.isoformat(),
            "sales_cutoff": cutoff.isoformat(),
            "sales_forecast": forecast,
            "stock_quantity": quantity,
            "recent_days": sum(cutoff - timedelta(days=RECENT_WINDOW - 1) <= day <= cutoff for day in history),
            "annual_day_available": target - timedelta(days=364) in history,
        }
