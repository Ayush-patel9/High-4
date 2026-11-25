import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_m5_errors import analyze


class ErrorAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute("""
            CREATE TABLE training AS SELECT * FROM (VALUES
              ('a', 'CA_1', 'x', DATE '2015-11-14', 0),
              ('b', 'CA_2', 'x', DATE '2015-11-14', 4),
              ('a', 'CA_1', 'x', DATE '2015-11-15', 1000)
            ) t(series_id, store_id, item_id, date, units_sold);
            CREATE TABLE predictions AS SELECT * FROM (VALUES
              ('a', DATE '2015-11-28', DATE '2015-11-14', 0, 1, 2),
              ('b', DATE '2015-11-28', DATE '2015-11-14', 4, 2, 1)
            ) p(series_id, date, forecast_cutoff, units_sold, y_hat, y_hat_moving_average)
        """)
        self.spec = dict(validation_start="2015-11-28", validation_end="2016-01-08",
                         fit_through="2015-11-14", validation_rows=2, forecast_comparison={
                             "lightgbm": dict(actual_units=4, absolute_error=3),
                             "moving_average": dict(actual_units=4, absolute_error=5)})

    def test_signed_errors_shares_and_cutoff_frozen_cohorts(self):
        rows = {(r["axis"], r["cohort"], r["model"]): r for r in analyze(self.db, self.spec)}
        overall = rows["overall", "all", "lightgbm"]
        self.assertEqual((overall["signed_error"], overall["wape"]), (-1, 0.75))
        self.assertEqual(rows["product_volume", "1 to <5", "lightgbm"]["rows"], 2)
        sparse = rows["zero_frequency", "75%+", "lightgbm"]
        self.assertIsNone(sparse["wape"])
        self.assertAlmostEqual(sparse["share_of_model_error"], 1 / 3)
        self.assertEqual(rows["store", "CA_2", "moving_average"]["signed_error"], -3)

    def test_out_of_window_row_rejected(self):
        self.db.execute("UPDATE predictions SET date = DATE '2016-01-09' WHERE series_id = 'a'")
        with self.assertRaisesRegex(ValueError, "validation predictions"):
            analyze(self.db, self.spec)
