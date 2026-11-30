"""Explicitly open the final holdout and score the unchanged reference LightGBM."""
import argparse
import hashlib
import json
import math
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from build_m5_features import GROUPS, EXTRA_FEATURES
from m5_feature_sql import build_feature_table
from m5_metrics import point_metrics
from prepare_m5_subset import verify_source, SOURCE_URL, SOURCE_SHA256, RAW_FILENAME
from train_m5_models import PROJECT, FROZEN_FEATURES, load_saved_model, predict, matches_feature_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--open-holdout', action='store_true', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = PROJECT / 'data' / RAW_FILENAME
    verify_source(source)
    model_dir = PROJECT / 'models/m5_phase7'
    model_path = model_dir / 'point_model.txt'
    reference = json.loads((model_dir / 'validation_report.json').read_text())
    content = FROZEN_FEATURES.read_bytes()
    frozen = json.loads(content)
    if not matches_feature_digest(content, reference['frozen_predictors_sha256']):
        raise ValueError('Feature provenance mismatch')
    model = load_saved_model(model_path)
    columns = frozen['selected_features']
    if model.feature_name() != columns:
        raise ValueError('Model feature order mismatch')
    # Persist the exact model and protocol before accessing any holdout labels.
    result = {
        'model': 'unchanged Phase 7 reference LightGBM', 'retrained': False,
        'model_sha256_lf': hashlib.sha256(model_path.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
        'source_url': SOURCE_URL, 'source_sha256_verified': SOURCE_SHA256,
        'fit_through': '2015-11-14', 'forecast_lead_days': 14,
        'test_start': '2016-01-09', 'test_end': '2016-06-19',
        'policy': 'Point forecast only. No tuning or model selection from test results.',
        'test_protocol': 'Fixed saved model; rolling observed history available through t-14, including earlier test observations.',
        'splits': {},
    }
    output = args.output_dir / 'evaluation.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('Source checksum verified. Model frozen. Opening holdout explicitly.', flush=True)
    with duckdb.connect(config={'threads': 4, 'memory_limit': '2GB',
                                'temp_directory': str(args.output_dir / 'spill')}) as db:
        db.read_parquet(str(source)).filter("state_id='CA' AND dept_id='FOODS_3'").create_view('retail')
        db.execute('''CREATE TEMP TABLE development AS
            SELECT id AS series_id, item_id, store_id, unnest(timestamp)::DATE AS date,
                   unnest(target)::INTEGER AS units_sold, unnest(snap_CA) AS snap_CA
            FROM retail''')
        db.execute("DELETE FROM development WHERE date < DATE '2012-01-01'")
        count, unique, invalid = db.sql('''SELECT count(*), count(DISTINCT (series_id,date)),
            count(*) FILTER (WHERE units_sold IS NULL OR units_sold < 0)
            FROM development''').fetchall()[0]
        if count != 4548856 or unique != count or invalid:
            raise ValueError('Unexpected source row coverage or labels')
        # Eligible series require at least one valid development observation.
        db.execute("CREATE TEMP TABLE eligible AS SELECT DISTINCT series_id FROM development WHERE date < DATE '2016-01-09'")
        result['excluded_test_rows'], result['excluded_test_series'] = db.sql('''
            SELECT count(*), count(DISTINCT series_id) FROM development
            WHERE date >= DATE '2016-01-09' AND series_id NOT IN (SELECT series_id FROM eligible)''').fetchall()[0]
        print('Building date-safe features over complete observed timeline.', flush=True)
        build_feature_table(db, GROUPS, EXTRA_FEATURES)
        windows = [('training', date(2012,1,1), date(2015,11,14)),
                   ('validation', date(2015,11,28), date(2016,1,8)),
                   ('test', date(2016,1,9), date(2016,6,19))]
        for role, start, end in windows:
            frame = db.sql('''SELECT * FROM features WHERE date BETWEEN ? AND ?
                AND series_id IN (SELECT series_id FROM eligible) ORDER BY series_id,date''',
                params=[start,end]).df()
            for column, categories in reference['categorical_values'].items():
                frame[column] = frame[column].astype(pd.CategoricalDtype(categories=categories))
            forecast = predict(model, frame, columns, reference['point_configuration']['rounds'])
            actual = frame.units_sold.to_numpy(dtype=np.float64)
            metrics = point_metrics(actual, forecast)
            independent = math.fsum(abs(float(a)-float(p)) for a,p in zip(actual,forecast,strict=True)) / math.fsum(map(float,actual))
            if not math.isclose(metrics['wape'], independent, rel_tol=1e-12):
                raise ValueError('Independent WAPE mismatch')
            if role == 'validation' and not math.isclose(metrics['wape'],
                    reference['latest_development_validation']['forecast_comparison']['lightgbm']['wape'], rel_tol=1e-9):
                raise ValueError('Validation does not reproduce saved reference')
            expected = {'training':3831588,'validation':138054,'test':535781}[role]
            if len(frame) != expected:
                raise ValueError('Unexpected evaluated row count')
            result['splits'][role] = dict(metrics, rows=len(frame), start=str(start), end=str(end),
                zero_sales_fraction=float(np.mean(actual==0)), mean_sales=float(actual.mean()),
                in_sample=role=='training')
            if role == 'test':
                predictions = frame[['series_id','date','units_sold']].copy()
                predictions['forecast_cutoff'] = predictions.date - pd.Timedelta(days=14)
                predictions['y_hat'] = forecast
                db.from_df(predictions).write_parquet(str(args.output_dir/'test_predictions.parquet'), compression='zstd')
            output.write_text(json.dumps(result, indent=2) + '\n')
            print(role + ': ' + json.dumps(result['splits'][role]), flush=True)
            del frame, actual, forecast
    print('Saved ' + str(output), flush=True)


if __name__ == '__main__':
    main()
