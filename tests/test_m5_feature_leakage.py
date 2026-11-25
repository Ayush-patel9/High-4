import statistics
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_m5_features import EXTRA_FEATURES, GROUPS, fit_preprocessing, transform_features
from m5_feature_sql import build_feature_table, historical


START = date(2014, 1, 1)


def day(offset):
    return START + timedelta(days=offset)


def sample_features(target_day=400, fit_day=386, shift_after=None, missing_day=None, unlabeled=False):
    with duckdb.connect(config={"threads": 2}) as db:
        db.execute("""
            CREATE TEMP TABLE development AS
            SELECT item_id || '_' || store_id AS series_id, item_id, store_id,
                   DATE '2014-01-01' + i::INT AS date, false AS snap_CA,
                   CASE
                       WHEN ? AND i = ? THEN NULL
                       WHEN i > ? THEN (i + 1) * multiplier + 100000
                       WHEN i % 5 = 0 THEN 0
                       ELSE i * multiplier
                   END AS units_sold
            FROM range(431) AS days(i)
            CROSS JOIN (VALUES ('A', 'CA_1', 1, 0), ('A', 'CA_2', 2, 0),
                               ('B', 'CA_1', 3, 150), ('NEW', 'CA_3', 4, 390))
                AS series(item_id, store_id, multiplier, first_day)
            WHERE i >= first_day AND NOT (item_id = 'A' AND store_id = 'CA_1' AND i = ?)
        """, [unlabeled, target_day, shift_after if shift_after is not None else 431,
              missing_day if missing_day is not None else -1])
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        fit_preprocessing(db, day(fit_day))
        relation = transform_features(db, day(fit_day), day(target_day), day(target_day))
        columns = relation.columns
        return {row[0]: dict(zip(columns, row)) for row in relation.fetchall()}


class M5FeatureLeakageTest(unittest.TestCase):
    def test_future_sales_can_shift_without_changing_any_predictor(self):
        original = sample_features()["A_CA_1"]
        shifted = sample_features(shift_after=386)["A_CA_1"]
        self.assertNotEqual(original.pop("units_sold"), shifted.pop("units_sold"))
        self.assertEqual(original, shifted)
        self.assertEqual(original["forecast_cutoff"], day(386))
        self.assertEqual(original["sales_lag_14d"], 386)
        self.assertEqual(original["sales_lag_35d"], 0)
        self.assertEqual(original["sales_lag_364d"], 36)
        self.assertNotEqual(sample_features(shift_after=385)["A_CA_1"]["sales_lag_14d"], 386)

    def test_training_row_uses_its_own_cutoff_for_preprocessing(self):
        original = sample_features(target_day=350)["A_CA_1"]
        shifted = sample_features(target_day=350, shift_after=336)["A_CA_1"]
        original.pop("units_sold")
        shifted.pop("units_sold")
        self.assertEqual(original, shifted)
        self.assertEqual(original["preprocessing_cutoff"], day(336))

    def test_validation_transforms_use_a_frozen_training_snapshot(self):
        original = sample_features(fit_day=370)["A_CA_1"]
        shifted = sample_features(fit_day=370, shift_after=370)["A_CA_1"]
        self.assertEqual(original["preprocessing_cutoff"], day(370))
        self.assertNotEqual(original["sales_lag_14d"], shifted["sales_lag_14d"])
        for name in ("item_target_mean", "store_target_mean", "sales_lag_42d_scaled"):
            self.assertEqual(original[name], shifted[name])

        training_lags = [
            history_day * multiplier if history_day % 5 else 0
            for multiplier, series_start in ((1, 0), (2, 0), (3, 150))
            for history_day in range(series_start, 370 - 14 + 1)
        ]
        expected = (386 - statistics.mean(training_lags)) / statistics.pstdev(training_lags)
        self.assertAlmostEqual(original["sales_lag_14d_scaled"], expected, places=6)

    def test_missing_dates_unknown_categories_and_unlabeled_rows(self):
        rows = sample_features(missing_day=386, unlabeled=True)
        main = rows["A_CA_1"]
        self.assertIsNone(main["units_sold"])
        self.assertIsNone(main["sales_lag_14d"])
        self.assertIsNone(main["sales_lag_14d_scaled"])
        self.assertEqual(main["sales_observed_days_28d"], 27)
        self.assertAlmostEqual(main["sales_zero_fraction_28d"], 6 / 27, places=6)
        self.assertEqual(rows["NEW_CA_3"]["item_code"], -1)
        self.assertEqual(rows["NEW_CA_3"]["store_code"], -1)

    def test_calendar_flags_are_derived_from_the_target_date(self):
        thanksgiving = (date(2014, 11, 27) - START).days
        row = sample_features(target_day=thanksgiving)["A_CA_1"]
        self.assertTrue(row["is_thanksgiving"])
        self.assertEqual(row["day_of_week"], 4)
        self.assertEqual(row["day_of_year"], 331)
        self.assertEqual(row["iso_week_of_year"], 48)
        with self.assertRaises(ValueError):
            historical("avg(units_sold)", 20, 13)


if __name__ == "__main__":
    unittest.main()
