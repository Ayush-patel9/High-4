"""Frozen, common two-dataset comparison. Existing test periods are already known."""
import argparse
import hashlib
import json
import math
import pickle
import platform
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost
from threadpoolctl import threadpool_limits

from benchmark_retail_models import MODEL_NAMES, fit_predict
from build_m5_features import GROUPS, EXTRA_FEATURES
from m5_feature_sql import build_feature_table
from m5_metrics import point_metrics, stocking_metrics, stock_quantity
from prepare_m5_subset import SOURCE_SHA256
from train_m5_models import PROJECT

FEATURES = ['sales_lag_14d','sales_lag_21d','sales_lag_28d','sales_lag_42d',
            'sales_lag_56d','sales_lag_364d','sales_mean_7d','sales_mean_28d',
            'sales_mean_56d','sales_std_28d','sales_nonzero_rate_28d',
            'sales_observed_days_28d','day_of_week','month','day_of_month',
            'day_of_year','iso_week_of_year']
FAVORITA_SHA = '67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b'


def score(actual, forecast):
    values = point_metrics(actual, forecast, allow_fractional=True)
    cost = stocking_metrics(actual, forecast, allow_fractional=True)
    # Independent reduction catches precision/denominator regressions.
    independent = math.fsum(abs(float(a)-float(p)) for a,p in zip(actual,forecast,strict=True))
    if not math.isclose(values['absolute_error'], independent, rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError('Metric summation disagreement')
    return dict(values, rows=len(actual), mae=values['absolute_error']/len(actual),
                rmse=float(np.sqrt(np.mean((actual-forecast)**2))),
                bias=float((forecast.sum()-actual.sum())/actual.sum()) if actual.sum() else None,
                nsc=cost['nsc'], shortage=cost['understock_units'], excess=cost['overstock_units'],
                cost=cost['cost'], mean_sales=float(actual.mean()),zero_fraction=float(np.mean(actual==0)))


def summarize(frame, prediction, profiles):
    f=frame[['series_id','store_id','date','units_sold']].join(profiles,on='series_id').copy()
    f['prediction']=prediction
    f['date']=f.date.dt.strftime('%Y-%m-%d')
    result={}
    for dimension in ['store_id','volume','sparsity','date']:
        result[dimension]=[dict(group=str(label),predicted_sales=float(part.prediction.sum()),
                               **score(part.units_sold.to_numpy(dtype=float),part.prediction.to_numpy()))
                           for label,part in f.groupby(dimension,observed=True,sort=True)]
    # Calibration bins are descriptive, never used for fitting.
    f['bin']=pd.qcut(f.prediction.rank(method='first'),10,labels=False)
    result['calibration']=[dict(group=str(i+1),actual_mean=float(p.units_sold.mean()),
        forecast_mean=float(p.prediction.mean()),rows=len(p)) for i,p in f.groupby('bin')]
    return result


def run_dataset(name, output):
    source=PROJECT/'data'/('m5_1D_autogluon.parquet' if name=='m5' else 'favorita_stores_1D_autogluon.parquet')
    with source.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest != (SOURCE_SHA256 if name=='m5' else FAVORITA_SHA):
        raise ValueError('Source checksum mismatch')
    with duckdb.connect(config={'threads':4,'memory_limit':'2GB','temp_directory':str(output/('spill_'+name))}) as db:
        db.read_parquet(str(source)).create_view('raw')
        if name=='m5':
            db.execute("CREATE TEMP VIEW chosen AS SELECT * FROM raw WHERE state_id='CA' AND dept_id='FOODS_3'")
            target='target'; item='item_id'; store='store_id'; start=date(2012,1,1)
        else:
            db.execute('CREATE TEMP VIEW chosen AS SELECT * FROM raw ORDER BY sha256(id),id LIMIT 632')
            target='sales'; item='family'; store='store_nbr::VARCHAR'; start=date(2013,1,1)
        mismatch=db.sql(f'SELECT count(*) FROM chosen WHERE len(timestamp) IS DISTINCT FROM len({target})').fetchall()[0][0]
        if mismatch: raise ValueError('Misaligned arrays')
        db.execute(f'''CREATE TEMP TABLE expanded AS SELECT id AS series_id,{item} AS item_id,
            {store} AS store_id,unnest(timestamp)::DATE AS date,unnest({target})::DOUBLE AS units_sold,
            NULL::FLOAT AS snap_CA FROM chosen''')
        db.execute(f"CREATE TEMP VIEW development AS SELECT * FROM expanded WHERE date >= DATE '{start}'")
        # DuckDB cannot parameterize persisted views in all versions.
        end,rows,unique,invalid=db.sql('''SELECT max(date),count(*),count(DISTINCT(series_id,date)),
            count(*) FILTER(WHERE date IS NULL OR units_sold IS NULL OR NOT isfinite(units_sold) OR units_sold<0)
            FROM development''').fetchall()[0]
        if rows!=unique or invalid: raise ValueError('Invalid source labels or keys')
        days=(end-start).days+1; n_test=round(.1*days)
        test_start=end-timedelta(days=n_test-1); valid_start=test_start-timedelta(days=42)
        cutoff=valid_start-timedelta(days=14)
        build_feature_table(db,GROUPS,EXTRA_FEATURES)
        # Full history remains present while every window expression is computed.
        projection=','.join(FEATURES)
        train=db.sql(f'SELECT series_id,store_id,date,units_sold,{projection} FROM features WHERE date<=? ORDER BY series_id,date',params=[cutoff]).df()
        profiles=train.groupby('series_id').units_sold.agg(mean='mean',zero=lambda x:float((x==0).mean()))
        profiles['volume']=pd.qcut(profiles['mean'].rank(method='first'),3,labels=['low','medium','high']).astype(str)
        profiles['sparsity']=pd.cut(profiles.zero,[-.001,.25,.75,1.001],labels=['<25%','25–75%','75%+']).astype(str)
        profiles=profiles[['volume','sparsity']]
        indices=np.sort(np.random.default_rng(42).choice(len(train),min(250000,len(train)),replace=False))
        sample=train.iloc[indices]
        def matrix(frame):
            return np.nan_to_num(frame[FEATURES].to_numpy(dtype=np.float32,na_value=np.nan),nan=-1.,posinf=-1.,neginf=-1.)
        x_train=matrix(sample); y_train=sample.units_sold.to_numpy(dtype=np.float32)
        frames={'training_sample':sample}
        for role,lower,upper in [('validation',valid_start,test_start-timedelta(days=1)),('test',test_start,end)]:
            f=db.sql(f'SELECT series_id,store_id,date,units_sold,{projection} FROM features WHERE date BETWEEN ? AND ? ORDER BY series_id,date',params=[lower,upper]).df()
            frames[role]=f[f.series_id.isin(profiles.index)].copy()
        excluded=db.sql('''SELECT count(*),count(DISTINCT series_id) FROM development WHERE date>=?
            AND series_id NOT IN (SELECT series_id FROM development WHERE date<?)''',params=[test_start,test_start]).fetchall()[0]
        total_test=db.sql('SELECT count(*) FROM development WHERE date>=?',params=[test_start]).fetchall()[0][0]
        if len(frames['test'])!=total_test-excluded[0]: raise ValueError('Test eligibility differs from development history')
        spec=dict(source_sha256=digest,series=db.sql('SELECT count(DISTINCT series_id) FROM development').fetchall()[0][0],
                  rows=rows,start=str(start),end=str(end),timeline_days=days,n_test=n_test,test_start=str(test_start),
                  validation_start=str(valid_start),validation_end=str(test_start-timedelta(days=1)),fit_through=str(cutoff),
                  training_rows=len(train),training_sample_rows=len(sample),excluded_test_rows=excluded[0],excluded_test_series=excluded[1],
                  training_sample_sha256=hashlib.sha256(sample[['series_id','date']].to_csv(index=False).encode()).hexdigest(),models={},baselines={})
        predictions={role:f[['series_id','store_id','date','units_sold']].copy() for role,f in frames.items() if role!='training_sample'}
        # Freeze nearest-integer M5 policy and continuous Favorita policy, without cost tuning.
        for model_name in MODEL_NAMES:
            print(name+' fitting '+model_name,flush=True)
            model_path=output/(name+'_'+model_name+('.txt' if model_name=='lightgbm_l1' else '.pkl'))
            with threadpool_limits(limits=6):
                _,model,efficiency=fit_predict(model_name,x_train,y_train,matrix(frames['validation']),FEATURES,save_path=model_path)
                model_result=dict(efficiency,artifact=model_path.name,artifact_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),splits={})
                if model_name=='pca_ridge':
                    pca=model.named_steps['pca']
                    model_result['pca_components']=int(pca.n_components_)
                    model_result['pca_explained_variance']=float(pca.explained_variance_ratio_.sum())
                for role,frame in frames.items():
                    x=matrix(frame); t=perf_counter()
                    raw=model.predict(x,num_threads=6) if isinstance(model,lgb.Booster) else model.predict(x)
                    forecast=np.maximum(np.asarray(raw,dtype=float),0)
                    seconds=perf_counter()-t
                    actual=frame.units_sold.to_numpy(dtype=float)
                    quantity=stock_quantity(forecast,rounding='nearest') if name=='m5' else forecast.copy()
                    policy=stocking_metrics(actual,quantity,allow_fractional=True)
                    record=dict(score(actual,forecast),inference_seconds=seconds,
                                stocking_policy='nearest_integer' if name=='m5' else 'continuous_sales_units',
                                operational_nsc=policy['nsc'],operational_shortage=policy['understock_units'],operational_excess=policy['overstock_units'])
                    model_result['splits'][role]=record
                    if role!='training_sample':
                        record['analysis']=summarize(frame,forecast,profiles)
                        predictions[role]['y_hat_'+model_name]=forecast
                        predictions[role]['q_'+model_name]=quantity
            spec['models'][model_name]=model_result
            (output/(name+'_progress.json')).write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
            print(name+' '+model_name+' validation='+str(model_result['splits']['validation']['wape'])+' test='+str(model_result['splits']['test']['wape']),flush=True)
        means=train.groupby('series_id').units_sold.mean()
        for role,frame in frames.items():
            if role=='training_sample':continue
            average=frame.series_id.map(means)
            for key,p in {'moving_average':frame.sales_mean_28d.fillna(average),'seasonal_naive':frame.sales_lag_14d.fillna(average),'series_average':average}.items():
                spec['baselines'].setdefault(key,{})[role]=score(frame.units_sold.to_numpy(dtype=float),p.to_numpy(dtype=float))
        for role,frame in predictions.items():
            frame['forecast_cutoff']=frame.date-pd.Timedelta(days=14)
            db.from_df(frame).write_parquet(str(output/(name+'_'+role+'_predictions.parquet')),compression='zstd')
        return spec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    report=dict(protocol='Fixed 17-feature, 250000-row sample, same eight estimators on both datasets. Test periods already known; final comparison is descriptive, not an untouched confirmation.',
        features=FEATURES,forecast_lead_days=14,seed=42,shortage_cost=2,excess_cost=1,
        selected_analyses=['Data and prediction visualization','Model efficiency','Error analysis'],
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lgb.__version__,xgboost=xgboost.__version__,duckdb=duckdb.__version__),datasets={})
    (args.output_dir/'frozen_protocol.json').write_text(json.dumps(report,indent=2)+'\n')
    for name in ['m5','favorita']:
        report['datasets'][name]=run_dataset(name,args.output_dir)
        (args.output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
