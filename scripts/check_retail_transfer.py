"""Fixed-budget LightGBM diagnostic on 40% of complete daily sales series."""
import argparse
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from build_m5_features import GROUPS, EXTRA_FEATURES
from m5_feature_sql import build_feature_table
from train_m5_models import PROJECT


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if not len(actual) or actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Invalid aligned observations')
    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError('Negative observations or predictions')
    total = float(actual.sum())
    error = float(np.abs(actual-predicted).sum())
    return dict(rows=len(actual), actual_sales=total, absolute_error=error,
                wape=error/total if total else None, mae=error/len(actual),
                mean_sales=float(actual.mean()), zero_fraction=float(np.mean(actual==0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with args.source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    ref = json.loads((PROJECT/'models/m5_phase7/validation_report.json').read_text())
    columns = ref['predictors']
    report = dict(source_sha256=digest, sampling='Lowest SHA256(id), nearest 40% of complete series',
                  feature_columns=columns, configuration=ref['point_configuration'],
                  forecast_lead_days=14, retrained_on_new_dataset=True,
                  covariates='Sales history and calendar only; excludes contemporaneous oil, promotions and holidays',
                  test_protocol='Fixed fit; observed history updates through t-14. No test tuning.', results={})
    with duckdb.connect(config={'threads':4,'memory_limit':'2GB','temp_directory':str(args.output_dir/'spill')}) as db:
        db.read_parquet(str(args.source)).create_view('raw')
        ids = db.sql('SELECT id FROM raw ORDER BY sha256(id), id').fetchall()
        if len(set(row[0] for row in ids)) != len(ids):
            raise ValueError('Source IDs must be unique')
        take = round(.4*len(ids))
        selected = pd.DataFrame({'id':[row[0] for row in ids[:take]]})
        db.register('selected', selected)
        mismatch = db.sql('SELECT count(*) FROM raw JOIN selected USING(id) WHERE len(timestamp) != len(sales) OR len(timestamp)=0').fetchall()[0][0]
        if mismatch:
            raise ValueError('Misaligned source arrays')
        db.execute('''CREATE TEMP TABLE development AS SELECT id AS series_id,
            family AS item_id, store_nbr::VARCHAR AS store_id,
            unnest(timestamp)::DATE AS date, unnest(sales)::DOUBLE AS units_sold,
            NULL::FLOAT AS snap_CA FROM raw JOIN selected USING(id)''')
        start,end,days,rows,unique,invalid = db.sql('''SELECT min(date),max(date),count(DISTINCT date),count(*),
            count(DISTINCT(series_id,date)), count(*) FILTER(WHERE date IS NULL OR units_sold IS NULL
            OR NOT isfinite(units_sold) OR units_sold < 0) FROM development''').fetchall()[0]
        if rows != unique or invalid or days != (end-start).days+1:
            raise ValueError('Invalid labels, dates or keys')
        test_start = end-timedelta(days=round(.1*days)-1)
        valid_start = test_start-timedelta(days=42)
        cutoff = valid_start-timedelta(days=14)
        report.update(source_series=len(ids), selected_series=take, selected_rows=rows,
            series_fraction=take/len(ids), source_rows=db.sql('SELECT sum(len(sales)) FROM raw').fetchall()[0][0],
            fit_through=str(cutoff), validation_start=str(valid_start), test_start=str(test_start), end=str(end))
        (args.output_dir/'protocol.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('feature_columns','configuration','results')}),flush=True)
        build_feature_table(db,GROUPS,EXTRA_FEATURES)
        # Audit raw lag-14 alignment independently of the feature expression.
        mismatches = db.sql('''SELECT count(*) FROM features f LEFT JOIN development h
            ON f.series_id=h.series_id AND h.date=f.date-14
            WHERE f.sales_lag_14d IS DISTINCT FROM h.units_sold::FLOAT''').fetchall()[0][0]
        if mismatches:
            raise ValueError('Lag alignment mismatch')
        query = 'SELECT series_id,date,units_sold,' + ','.join(columns) + ' FROM features WHERE date BETWEEN ? AND ? ORDER BY series_id,date'
        train = db.sql(query,params=[start,cutoff]).df()
        cats = {c:pd.CategoricalDtype(sorted(train[c].dropna().unique())) for c in ref['categorical_values']}
        for c,dtype in cats.items():
            train[c]=train[c].astype(dtype)
        print('Fitting same 220-round L1 LightGBM configuration on '+str(len(train))+' rows',flush=True)
        model = lgb.train(ref['point_configuration']['parameters'],
            lgb.Dataset(train[columns],label=train.units_sold,categorical_feature=list(cats)),
            num_boost_round=ref['point_configuration']['rounds'])
        model.save_model(str(args.output_dir/'point_model.txt'))
        means = train.groupby('series_id').units_sold.mean()
        fallback = float(train.units_sold.mean())
        windows=[('training',start,cutoff),('validation',valid_start,test_start-timedelta(days=1)),('test',test_start,end)]
        for role,lower,upper in windows:
            frame = train if role=='training' else db.sql(query,params=[lower,upper]).df()
            eligible = frame.series_id.isin(means.index)
            excluded = int((~eligible).sum())
            frame=frame.loc[eligible].copy()
            for c,dtype in cats.items():
                frame[c]=frame[c].astype(dtype)
            actual=frame.units_sold.to_numpy()
            prediction=np.maximum(model.predict(frame[columns],num_threads=6),0)
            average=frame.series_id.map(means).fillna(fallback)
            predictions={'lightgbm':prediction,'moving_average':frame.sales_mean_28d.fillna(average).to_numpy(),
                         'seasonal_naive':frame.sales_lag_14d.fillna(average).to_numpy(),
                         'series_average':average.to_numpy()}
            scores={name:metrics(actual,p) for name,p in predictions.items()}
            report['results'][role]=dict(start=str(lower),end=str(upper),excluded_rows=excluded,in_sample=role=='training',models=scores)
            print(role+': '+json.dumps(scores),flush=True)
            if role!='training':
                saved=frame[['series_id','date','units_sold']].copy()
                saved['forecast_cutoff']=saved.date-pd.Timedelta(days=14)
                for name,p in predictions.items():
                    saved[name]=p
                db.from_df(saved).write_parquet(str(args.output_dir/(role+'_predictions.parquet')),compression='zstd')
            (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
