import json
import hashlib
import zipfile
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_fev_daily_features import build_one
from m5_metrics import point_metrics,stocking_metrics


class FinalProtocolTests(unittest.TestCase):
    def test_published_archives_match_manifest(self):
        root=Path(__file__).resolve().parents[1]
        for name,meta in json.loads((root/'results/artifact_manifest.json').read_text()).items():
            self.assertNotIn('\\',name,'Published manifest paths must be portable')
            path=root/name
            self.assertEqual(path.stat().st_size,meta['bytes'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),meta['sha256'])
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
        report=json.loads((root/'reports/final_comparison.json').read_text())
        for name,dataset in report['datasets'].items():
            with zipfile.ZipFile(root/'models/final'/f'{name}_models.zip') as archive:
                for model in dataset['models'].values():
                    self.assertEqual(hashlib.sha256(archive.read(model['artifact'])).hexdigest(),model['artifact_sha256'])

    def test_fractional_denominator_is_not_truncated(self):
        self.assertAlmostEqual(point_metrics([.25,1.5],[0,1],allow_fractional=True)['wape'],.75/1.75)
        self.assertAlmostEqual(stocking_metrics([.25,1.5],[0,1],allow_fractional=True)['nsc'],1.5/1.75)

    def test_embargo_context_is_retained_for_rolling_features(self):
        with tempfile.TemporaryDirectory() as tmp,duckdb.connect() as db:
            root=Path(tmp)
            db.sql("SELECT 's' AS series_id,'store' AS store_id,DATE '2020-01-01'+i::INTEGER AS date,i::DOUBLE AS units_sold FROM range(60) t(i)").write_parquet(str(root/'panel.parquet'))
            spec=dict(name='sample',panel_file='panel.parquet',training_cutoff='2020-02-05',validation_start='2020-02-19',validation_end='2020-02-29')
            build_one(db,root,spec)
            value=db.sql("SELECT sales_lag_14d,sales_observed_days_28d FROM read_parquet(?) WHERE date=DATE '2020-02-20'",params=[str(root/'sample_features.parquet')]).fetchall()[0]
            self.assertEqual(value,(36.,28.))

    def test_final_report_model_and_segment_totals_reconcile(self):
        path=Path(__file__).resolve().parents[1]/'reports/final_comparison.json'
        if not path.exists():self.skipTest('Final data not bundled yet')
        report=json.loads(path.read_text())
        for dataset in report['datasets'].values():
            self.assertEqual(len(dataset['models']),8)
            for model in dataset['models'].values():
                for role,score in model['splits'].items():
                    self.assertAlmostEqual(score['wape'],score['absolute_error']/score['actual_units'])
                    self.assertAlmostEqual(score['nsc'],(2*score['shortage']+score['excess'])/score['actual_units'])
                    if role=='training_sample':continue
                    for dim in ['store_id','volume','sparsity','date']:
                        segments=score['analysis'][dim]
                        self.assertEqual(sum(s['rows'] for s in segments),score['rows'])
                        self.assertAlmostEqual(sum(s['absolute_error'] for s in segments)/score['absolute_error'],1.)


if __name__=='__main__':unittest.main()
