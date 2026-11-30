"""Summarize fitting-period data only for the final two panels."""
import json
from pathlib import Path

import duckdb

ROOT=Path(__file__).resolve().parents[1]


def main():
    final=json.loads((ROOT/'reports/final_comparison.json').read_text(encoding="utf-8"))
    report={}
    with duckdb.connect(config={'threads':4,'memory_limit':'2GB'}) as db:
        for name,spec in final['datasets'].items():
            source=ROOT/'data'/('m5_1D_autogluon.parquet' if name=='m5' else 'favorita_stores_1D_autogluon.parquet')
            db.read_parquet(str(source)).create_view('raw')
            chosen="SELECT * FROM raw WHERE state_id='CA' AND dept_id='FOODS_3'" if name=='m5' else 'SELECT * FROM raw ORDER BY sha256(id),id LIMIT 632'
            target='target' if name=='m5' else 'sales'
            db.execute(f'''CREATE TEMP TABLE profile AS SELECT * FROM (
                SELECT id AS series_id,unnest(timestamp)::DATE AS date,unnest({target})::DOUBLE AS sales FROM ({chosen})
                ) expanded WHERE date BETWEEN DATE '{spec['start']}' AND DATE '{spec['fit_through']}' ''')
            rows,zeros,mean,std,maximum,p99,negative,missing,duplicates=db.sql('''SELECT count(*),count(*) FILTER(WHERE sales=0),avg(sales),stddev_pop(sales),max(sales),quantile_cont(sales,.99),count(*) FILTER(WHERE sales<0),count(*) FILTER(WHERE sales IS NULL OR NOT isfinite(sales)),count(*)-count(DISTINCT(series_id,date)) FROM profile''').fetchall()[0]
            gaps=db.sql("SELECT count(*) FROM (SELECT series_id,count(*) AS n,date_diff('day',min(date),max(date))+1 AS span FROM profile GROUP BY series_id) WHERE n!=span").fetchall()[0][0]
            report[name]=dict(scope='Fitting observations only; no validation/test labels',rows=rows,zero_fraction=zeros/rows,mean=mean,std=std,maximum=maximum,p99=p99,negative=negative,missing=missing,duplicates=duplicates,series_with_internal_gaps=gaps,
                weekday=[dict(day=day,mean=value) for day,value in db.sql('SELECT isodow(date),avg(sales) FROM profile GROUP BY 1 ORDER BY 1').fetchall()],
                monthly=[dict(month=str(month),mean=value) for month,value in db.sql("SELECT date_trunc('month',date)::DATE,avg(sales) FROM profile GROUP BY 1 ORDER BY 1").fetchall()])
            db.execute('DROP TABLE profile');db.execute('DROP VIEW raw')
    (ROOT/'reports/data_profile.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Profiled fitting periods for both datasets')


if __name__=='__main__':main()
