import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_m5_accuracy import independent_metrics, granularity
from m5_stocking_policies import integer_policy_candidates, select_integer_policy
from train_m5_models import load_saved_model, PROJECT
import train_m5_models as training
from build_m5_features import GROUPS, EXTRA_FEATURES
from m5_feature_sql import build_feature_table
from export_m5_dashboard import aggregate
from export_m5_model_comparison import accuracy_audit_summary


class AccuracyAuditTest(unittest.TestCase):
    def test_aggregation_can_cancel_large_individual_errors(self):
        frame = pd.DataFrame({"series_id": ["A_CA_1", "B_CA_1"],
                              "date": pd.to_datetime(["2015-01-01"]*2),
                              "units_sold": [0, 10]})
        scores = granularity(frame, np.array([5, 5]))
        self.assertEqual(scores["sku_store_day"], 1)
        self.assertEqual(scores["store_day"], 0)
        self.assertEqual(independent_metrics([0, 10], [5, 5])["nsc"], 1.5)

    def test_integer_calibration_compares_floor_nearest_and_ceiling(self):
        point = np.array([0.01, 0.1, 0.2, 1.1])
        actual = np.array([0, 0, 0, 1])
        quantities = integer_policy_candidates(point, quantile=point)
        selected, scores = select_integer_policy(actual, quantities)
        self.assertLess(scores[selected]["cost"], scores["point_ceiling"]["cost"])
        for values in quantities.values():
            self.assertTrue((values >= 0).all())
            np.testing.assert_array_equal(values, np.floor(values))

    def test_training_entrypoint_selects_integer_policy_and_preserves_export_schema(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            db.execute("""CREATE TABLE development AS
                SELECT 'FOODS_3_001_CA_1' AS series_id, 'FOODS_3_001' AS item_id, 'CA_1' AS store_id,
                DATE '2012-01-01' + i::INT AS date, (i % 7)::INT AS units_sold, false AS snap_CA
                FROM range(1469) days(i)""")
            build_feature_table(db, GROUPS, EXTRA_FEATURES)
            db.execute("CREATE VIEW all_features AS SELECT *, date - 14 AS forecast_cutoff FROM features")
            train_rows = db.sql("SELECT count(*) FROM features WHERE date <= DATE '2015-11-14'").fetchall()[0][0]
            valid_rows = db.sql("SELECT count(*) FROM features WHERE date BETWEEN DATE '2015-11-28' AND DATE '2016-01-08'").fetchall()[0][0]
            db.sql("SELECT * FROM all_features WHERE date <= DATE '2015-11-14'").write_parquet(str(root / "train.parquet"))
            db.sql("SELECT * FROM all_features WHERE date BETWEEN DATE '2015-11-28' AND DATE '2016-01-08'").write_parquet(str(root / "validation.parquet"))
            frozen = json.loads(training.FROZEN_FEATURES.read_text())
            (root / "frozen.json").write_text(json.dumps(frozen))
            manifest = {"selected_predictors": frozen["selected_features"], "additional_predictor_candidates": [],
                        "keys_and_target": ["series_id", "date", "forecast_cutoff", "units_sold"],
                        "preprocessing_fit_through": "2015-11-14",
                        "partitions": {"train": {"rows": train_rows},
                                       "validation": {"start_date": "2015-11-28", "end_date": "2016-01-08",
                                                      "rows": valid_rows}}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            output = root / "output"
            with patch.object(training, "FEATURE_DIR", root), patch.object(
                training, "FROZEN_FEATURES", root / "frozen.json"
            ), patch.object(training, "ROUND_GRID", (2,)), patch.object(
                training, "CONFIG_GRID", {"reference": {}}
            ), patch.object(sys, "argv", ["train", "--output-dir", str(output)]):
                training.main()
            report = json.loads((output / "validation_report.json").read_text())
            self.assertEqual(len(report["latest_development_validation"]["policy_comparison"]), 3)
            self.assertIn(report["policy_tuning"]["policy"], report["policy_tuning"]["integer_policy_trials"])
            rows = db.read_parquet(str(output / "validation_predictions.parquet")).df()
            np.testing.assert_array_equal(rows.q_selected, np.floor(rows.q_selected))
            np.testing.assert_array_equal(rows.q_equal_y_hat, rows.y_hat)
            exported = aggregate(output)
            self.assertEqual(len(exported["days"]), valid_rows)

    def test_dashboard_summary_uses_earlier_selected_policy(self):
        result = accuracy_audit_summary({"validation_start": "2015-11-28", "validation_end": "2016-01-08"})
        self.assertEqual(result["rounding"], "nearest")
        self.assertAlmostEqual(result["calibratedQuantileNsc"], 271176 / 267839)
        self.assertLess(result["dailyWape"], result["rowWape"])

    def test_model_loading_repairs_crlf_tree_offsets(self):
        source = PROJECT / "models/m5_phase7/point_model.txt"
        lf = source.read_bytes().replace(b"\r\n", b"\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.txt"
            path.write_bytes(lf.replace(b"\n", b"\r\n"))
            model = load_saved_model(path)
            self.assertEqual(model.num_trees(), 220)
            self.assertEqual(model.num_feature(), 21)
