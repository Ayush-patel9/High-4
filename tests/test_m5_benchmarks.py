import hashlib
import json
import sys
import unittest
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_m5_benchmarks import validate_report
from train_m5_models import feature_digest, matches_feature_digest
from benchmark_m5_algorithms import diagnostics, fold_frames, group_errors, model_suite, validate_source


class AlgorithmBenchmarkTest(unittest.TestCase):
    def test_exporter_rejects_missing_model_and_holdout_window(self):
        path = Path(__file__).resolve().parents[1] / "reports/m5_algorithm_benchmark.json"
        valid = json.loads(path.read_text(encoding="utf-8"))
        validate_report(valid)
        incomplete = json.loads(path.read_text(encoding="utf-8"))
        incomplete["records"].pop()
        with self.assertRaisesRegex(ValueError, "complete model"):
            validate_report(incomplete)
        contaminated = json.loads(path.read_text(encoding="utf-8"))
        contaminated["records"][0]["fold"]["end"] = "2016-01-09"
        with self.assertRaisesRegex(ValueError, "cutoff"):
            validate_report(contaminated)

    def test_feature_provenance_accepts_git_line_endings_and_legacy_reports(self):
        lf = b'{"feature": "lag14"}\n'
        crlf = lf.replace(b"\n", b"\r\n")
        self.assertEqual(feature_digest(lf), feature_digest(crlf))
        self.assertTrue(matches_feature_digest(crlf, feature_digest(lf)))
        self.assertTrue(matches_feature_digest(crlf, hashlib.sha256(crlf).hexdigest()))
        self.assertFalse(matches_feature_digest(lf + b"changed", feature_digest(lf)))

    def test_all_required_models_fit_and_pca_uses_training_statistics(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(160, 4)), columns=list("abcd"))
        x.loc[0, "a"] = np.nan
        y = np.maximum(2 + x.b * 2, 0)
        with threadpool_limits(limits=2):
            for name, model in model_suite().items():
                with self.subTest(model=name):
                    model.fit(x, y)
                    prediction = model.predict(x.iloc[:6])
                    self.assertEqual(len(prediction), 6)
                    self.assertTrue(np.isfinite(prediction).all())
                    if name == "pca_ridge":
                        before = model.named_steps["standardscaler"].mean_.copy()
                        model.predict(x.iloc[:6].fillna(0) + 10000)
                        np.testing.assert_array_equal(before, model.named_steps["standardscaler"].mean_)
                        self.assertGreaterEqual(model.named_steps["pca"].explained_variance_ratio_.sum(), 0.95)

    def test_row_errors_are_computed_before_group_aggregation(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2015-01-01"] * 2),
                              "store_id": ["CA_1"] * 2, "volume": ["<1"] * 2,
                              "zero_frequency": ["75%+"] * 2, "units_sold": [0, 10]})
        result = group_errors(frame, np.array([5, 5], dtype=np.float32))
        json.dumps(result, allow_nan=False)
        metrics = diagnostics(frame, np.array([5, 5], dtype=np.float32))
        self.assertEqual(metrics["absolute_error"], metrics["short_units"] + metrics["excess_units"])
        self.assertEqual(result["groups"]["store_id"][0]["wape"], 1)
        self.assertEqual(result["daily"][0]["signed_error"], 0)
        self.assertEqual(result["daily"][0]["absolute_error"], 10)

    def test_holdout_contamination_is_rejected(self):
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE development AS SELECT 'a' AS series_id,
                'x' AS item_id, 'CA_1' AS store_id, DATE '2016-01-09' AS date, 1 AS units_sold""")
            manifest = {"forecast_lead_days": 14, "holdout": {"start_date": "2016-01-09"}}
            with self.assertRaisesRegex(ValueError, "holdout"):
                validate_source(db, manifest)

    def test_training_sample_and_cohorts_stop_at_forecast_cutoff(self):
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE development AS SELECT 'a' AS series_id, 'CA_1' AS store_id,
                DATE '2014-01-01' + i::INT AS date,
                CASE WHEN i <= 386 THEN 0 ELSE 999 END AS units_sold
                FROM range(442) dates(i)""")
            db.execute("CREATE TABLE features AS SELECT *, units_sold::FLOAT AS example_feature FROM development")
            start = date(2015, 2, 5)  # 400 days after the first observation
            train, valid, meta = fold_frames(db, ["example_feature"], start, 100)
            self.assertLessEqual(train.date.max().date(), date(2015, 1, 22))
            self.assertEqual(set(valid.volume), {"<1"})
            self.assertEqual(set(valid.zero_frequency), {"75%+"})
            again, _, second = fold_frames(db, ["example_feature"], start, 100)
            self.assertEqual(meta["sample_sha256"], second["sample_sha256"])
            self.assertEqual(len(valid), 42)
