"""Check live inference without loading any training or test data."""

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from live_forecast import ForecastInputError, ForecastService, feature_row, read_history
from m5_feature_sql import COMMON_FEATURES


TARGET = date(2026, 12, 14)
CUTOFF = TARGET - timedelta(days=14)


class LiveForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = ForecastService()

    def test_feature_dates_and_missing_history(self):
        row = feature_row({
            TARGET - timedelta(days=364): 9.0,
            TARGET - timedelta(days=28): 4.0,
            CUTOFF: 0.0,
            CUTOFF + timedelta(days=1): 1_000.0,
        }, TARGET)[0]
        values = dict(zip(COMMON_FEATURES, row, strict=True))
        self.assertEqual(values["sales_lag_14d"], 0)
        self.assertEqual(values["sales_lag_21d"], -1)
        self.assertEqual(values["sales_lag_364d"], 9)
        self.assertEqual(values["sales_mean_7d"], 0)
        self.assertEqual(values["sales_mean_28d"], 2)
        self.assertEqual(values["sales_std_28d"], 2)
        self.assertEqual(values["sales_nonzero_rate_28d"], 0.5)
        self.assertEqual(values["sales_observed_days_28d"], 2)
        self.assertEqual(values["day_of_week"], TARGET.isoweekday())

    def test_input_checks(self):
        for sales, message in [
            ("2026-12-01,7", "after"),
            ("2026-11-30,1\n2026-11-30,2", "repeats"),
            ("2026-11-30,1.5", "whole units"),
            ("2026-11-30,NaN", "nonnegative"),
            ("2026-08-03,3", "56 days"),
        ]:
            with self.subTest(sales=sales), self.assertRaisesRegex(ForecastInputError, message):
                read_history(sales, "m5", CUTOFF)
        self.assertEqual(read_history("\ufeffdate,sales\r\n2026-11-30,2.5\r\n", "favorita", CUTOFF), {CUTOFF: 2.5})

    def test_both_released_models_make_forecasts(self):
        common = {"forecast_date": TARGET.isoformat()}
        low = self.service.forecast(dict(common, dataset="m5", sales_csv=f"{CUTOFF},0"))
        high = self.service.forecast(dict(common, dataset="m5", sales_csv=f"{CUTOFF},30"))
        family = self.service.forecast(dict(common, dataset="favorita", sales_csv=f"{CUTOFF},63.4"))
        self.assertGreater(high["sales_forecast"], low["sales_forecast"])
        self.assertIsInstance(high["stock_quantity"], int)
        self.assertEqual(family["stock_quantity"], family["sales_forecast"])
        self.assertEqual(high["sales_cutoff"], CUTOFF.isoformat())
        self.assertEqual(high["recent_days"], 1)


if __name__ == "__main__":
    unittest.main()
