import sys
import unittest
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_retail_transfer import metrics
from build_m5_features import GROUPS, EXTRA_FEATURES
from m5_feature_sql import build_feature_table


class RetailTransferTests(unittest.TestCase):
    def test_fractional_sales_are_preserved(self):
        result = metrics([0.25, 1.75], [0.5, 1.5])
        self.assertEqual(result['actual_sales'], 2.0)
        self.assertEqual(result['wape'], 0.25)
        with self.assertRaises(ValueError):
            metrics([1], [float('nan')])

    def test_future_sales_do_not_change_forecast_features(self):
        with duckdb.connect() as db:
            db.execute('''CREATE TEMP TABLE development AS
                SELECT 's' AS series_id, 'i' AS item_id, 'store' AS store_id,
                       DATE '2020-01-01' + n::INTEGER AS date,
                       (n % 9)::DOUBLE AS units_sold, NULL::FLOAT AS snap_CA
                FROM range(500) t(n)''')
            def snapshot():
                build_feature_table(db, GROUPS, EXTRA_FEATURES)
                values = db.sql("SELECT * EXCLUDE(series_id,date,units_sold,item_id,store_id,snap_CA) FROM features WHERE date=DATE '2021-02-01'").df().to_numpy(dtype=float)
                db.execute('DROP TABLE features')
                return values
            before = snapshot()
            db.execute("UPDATE development SET units_sold=100000 WHERE date > DATE '2021-02-01' - 14")
            np.testing.assert_allclose(before, snapshot(), equal_nan=True)


if __name__ == '__main__':
    unittest.main()
