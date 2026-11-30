import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_m5 import NEW_FEATURES, build_experiment_features, check_validation_coverage
import prepare_m5_development as prepare
from prepare_m5_development import expand_development
from split_m5_data import SPLIT_DIR


def row(change_after=500, missing=-1):
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE development AS
            SELECT 'A_CA_1' AS series_id, 'A' AS item_id, 'CA_1' AS store_id,
                   DATE '2014-01-01' + i::INT AS date, false AS snap_CA,
                   (i + CASE WHEN i > ? THEN 10000 ELSE 0 END)::INT AS units_sold
            FROM range(401) days(i) WHERE i != ?""", [change_after, missing])
        build_experiment_features(db)
        result = db.sql("SELECT * FROM features WHERE date = DATE '2014-01-01' + 400")
        return dict(zip(result.columns, result.fetchall()[0]))


class ExperimentFeatureTest(unittest.TestCase):
    def test_future_targets_do_not_change_predictors(self):
        original, changed = row(), row(change_after=386)
        for name in NEW_FEATURES:
            self.assertEqual(original[name], changed[name], name)
        self.assertNotEqual(original["units_sold"], changed["units_sold"])
        self.assertNotEqual(original["weekday_mean_8w"], row(change_after=385)["weekday_mean_8w"])

    def test_weekday_windows_are_date_based_and_ignore_gaps(self):
        original = row()
        self.assertEqual(original["weekday_mean_8w"], sum(range(337, 387, 7))/8)
        self.assertEqual(original["weekday_observations_8w"], 8)
        missing = row(missing=386)
        self.assertEqual(missing["weekday_observations_8w"], 7)
        self.assertEqual(missing["weekday_mean_8w"], sum(range(337, 380, 7))/7)
        self.assertEqual(original["sales_mean_84d"], (303+386)/2)

    def test_latest_scored_rows_and_dates_match_manifest(self):
        dates = pd.date_range("2015-11-28", periods=3)
        frame = pd.DataFrame({"date": dates.repeat(2)})
        expected = {"start_date": "2015-11-28", "end_date": "2015-11-30", "days": 3, "rows": 6}
        check_validation_coverage(frame, expected)
        missing_day = frame[frame.date != dates[1]]
        cases = (frame.iloc[1:], missing_day, pd.concat([missing_day, frame.iloc[:2]]))
        for incomplete in cases:
            with self.subTest(dates=incomplete.date.tolist()), self.assertRaisesRegex(ValueError, "manifest"):
                check_validation_coverage(incomplete, expected)

    def test_bootstrap_never_expands_holdout_targets(self):
        with TemporaryDirectory() as work, duckdb.connect() as db:
            path = Path(work)/"source.parquet"
            db.sql("""SELECT 'A_CA_1' AS id, 'A' AS item_id, 'CA_1' AS store_id,
                'CA' AS state_id, 'FOODS_3' AS dept_id,
                list(DATE '2012-01-01' + i::INT) AS timestamp,
                list(CASE WHEN i >= 90 THEN 999999 ELSE i END) AS target,
                list(false) AS snap_CA, list(1.5) AS sell_price FROM range(100) days(i)""").write_parquet(str(path))
            _, _, n_test, test_start = expand_development(db, path)
            self.assertEqual(n_test, 10)
            count, maximum, last = db.sql("SELECT count(*), max(units_sold), max(date) FROM development").fetchall()[0]
            self.assertEqual((count, maximum), (90, 89))
            self.assertLess(last, test_start)

            data_dir = Path(work)
            phase7 = data_dir / SPLIT_DIR.name
            phase7.mkdir()
            marker = phase7 / "manifest.json"
            marker.write_text("original Phase 7 manifest")
            experiment_dir = data_dir / prepare.EXPERIMENT_SPLIT_DIR.name
            with patch.object(prepare, "DATA_DIR", data_dir), patch.object(
                prepare, "EXPERIMENT_SPLIT_DIR", experiment_dir
            ), patch.object(prepare, "RAW_FILENAME", path.name), patch.object(
                prepare, "prepare_source"
            ), patch("builtins.print"), patch.object(sys, "argv", ["prepare_m5_development"]):
                prepare.main()
            self.assertEqual(marker.read_text(), "original Phase 7 manifest")
            manifest = json.loads((experiment_dir / "manifest.json").read_text())
            self.assertEqual(manifest["development"]["validation"]["rows"], 42)
            self.assertFalse((experiment_dir / "holdout").exists())


if __name__ == "__main__":
    unittest.main()
