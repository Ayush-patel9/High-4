import math
import sys
import unittest
from datetime import date
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m5_extended_features import build_extended_features, calendar_table, extended_names, holidays

TARGET = 420


def features(change_after=10_000, missing=-1, include_price=True):
    """Two items x two stores; sales after day ``change_after`` are inflated."""
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE development AS
            SELECT item || '_' || store AS series_id, item AS item_id, store AS store_id,
                   DATE '2014-01-01' + i::INT AS date, (i % 10 < 3) AS snap_CA,
                   (((i * 7 + length(item) + length(store)) % 5)
                     + CASE WHEN i > ? THEN 10000 ELSE 0 END)::INT AS units_sold,
                   (2.0 + (i // 7) * 0.01 + CASE WHEN i > ? THEN 50 ELSE 0 END)::DOUBLE AS sell_price_observed
            FROM range(TARGET + 1) days(i), (VALUES ('A'), ('BB')) items(item), (VALUES ('CA_1'), ('CA_22')) stores(store)
            WHERE NOT (i = ? AND item = 'A' AND store = 'CA_1')
        """.replace("TARGET", str(TARGET)), [change_after, change_after + 7, missing])
        build_extended_features(db, include_price=include_price, include_lift=True)
        result = db.sql(f"SELECT * FROM features WHERE series_id = 'A_CA_1' AND date = DATE '2014-01-01' + {TARGET}")
        return dict(zip(result.columns, result.fetchall()[0]))


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and (a == b or (
        isinstance(a, float) and math.isclose(a, b, rel_tol=1e-6))))


class ExtendedFeatureTest(unittest.TestCase):
    def test_changing_any_sales_after_cutoff_leaves_predictors_unchanged(self):
        original = features()
        # Every series, item and store total changes from t - 13 onward.
        changed = features(change_after=TARGET - 14)
        for name in extended_names(include_price=True, include_lift=True):
            self.assertTrue(same(original[name], changed[name]), name)
        self.assertNotEqual(original["units_sold"], changed["units_sold"])
        # ...and changing t - 14 itself does move the most recent windows.
        moved = features(change_after=TARGET - 15)
        for name in ("other_store_sales_lag_14d", "store_total_lag_14d", "item_mean_store_sales_7d",
                     "weekday_mean_8w"):
            self.assertFalse(same(original[name], moved[name]), name)

    def test_seasonal_lift_reads_only_last_year(self):
        row = features()
        for name in ("sales_mean_ly_28d", "item_mean_ly_target_15d", "store_total_ly_28d",
                     "dept_total_ly_target_15d"):
            self.assertIsNotNone(row[name], name)
        # Inflating everything from t - 356 onward leaves last-year windows (t-405..t-357) unchanged.
        changed = features(change_after=TARGET - 357)
        for name in ("sales_mean_ly_28d", "item_mean_ly_28d", "item_mean_ly_target_15d",
                     "store_total_ly_28d", "store_total_ly_target_15d", "dept_total_ly_28d",
                     "dept_total_ly_target_15d"):
            self.assertTrue(same(row[name], changed[name]), name)
        self.assertFalse(same(row["dept_total_mean_28d"], changed["dept_total_mean_28d"]))

    def test_price_uses_completed_weeks_only(self):
        # Prices change from t - 20 onward; the price features read t - 21 and earlier.
        original, changed = features(), features(change_after=TARGET - 27)
        self.assertTrue(same(original["price_lag_21d"], changed["price_lag_21d"]))

    def test_days_since_sale_and_gaps(self):
        row = features()
        self.assertGreaterEqual(row["days_since_sale"], 14)
        self.assertEqual(row["series_age_days"], TARGET)
        gap = features(missing=TARGET - 14)
        self.assertIsNone(gap["sales_lag_14d"])  # a missing date stays missing, not zero
        self.assertEqual(row["weekday_observations_8w"], 8)
        self.assertEqual(gap["weekday_observations_8w"], 7)

    def test_holiday_rules(self):
        self.assertEqual(holidays(2015)["thanksgiving"], date(2015, 11, 26))
        self.assertEqual(holidays(2016)["super_bowl"], date(2016, 2, 7))
        self.assertEqual(holidays(2015)["memorial_day"], date(2015, 5, 25))
        self.assertEqual(holidays(2015)["easter"], date(2015, 4, 5))
        table = calendar_table(date(2015, 12, 20), date(2016, 1, 5)).set_index("date")
        self.assertEqual(table.loc["2015-12-24", "days_to_christmas"], 1)
        self.assertEqual(table.loc["2015-12-28", "days_to_new_year"], 4)
        self.assertTrue(math.isnan(table.loc["2015-12-20", "days_to_thanksgiving"]))


if __name__ == "__main__":
    unittest.main()
