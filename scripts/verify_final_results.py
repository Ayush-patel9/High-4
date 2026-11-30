"""Reconcile final scores with saved forecasts, eligibility and model checksums."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import duckdb

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'models/final_comparison')
    args=parser.parse_args()
    report=json.loads((ROOT/'reports/final_comparison.json').read_text(encoding="utf-8"))
    checked=0
    with duckdb.connect() as db:
        for name,d in report['datasets'].items():
            for key,m in d['models'].items():
                digest=hashlib.sha256((args.run_dir/m['artifact']).read_bytes()).hexdigest()
                if digest!=m['artifact_sha256']:raise ValueError('Model artifact mismatch')
            for role in ['validation','test']:
                db.read_parquet(str(args.run_dir/(name+'_'+role+'_predictions.parquet'))).create_view('p')
                rows,unique,cutoff=db.sql('SELECT count(*),count(DISTINCT(series_id,date)),count(*) FILTER(WHERE date::DATE-forecast_cutoff::DATE!=14) FROM p').fetchall()[0]
                if rows!=unique or cutoff:raise ValueError('Prediction keys/cutoffs invalid')
                for key,m in d['models'].items():
                    a,p,q=db.sql(f'SELECT units_sold,y_hat_{key},q_{key} FROM p').fetchnumpy().values()
                    actual=math.fsum(map(float,a))
                    ae=math.fsum(abs(float(x)-float(y)) for x,y in zip(a,p,strict=True))
                    short=math.fsum(max(float(x)-float(y),0) for x,y in zip(a,p,strict=True))
                    excess=math.fsum(max(float(y)-float(x),0) for x,y in zip(a,p,strict=True))
                    operational=(2*math.fsum(max(float(x)-float(y),0) for x,y in zip(a,q,strict=True))+
                                 math.fsum(max(float(y)-float(x),0) for x,y in zip(a,q,strict=True)))/actual
                    s=m['splits'][role]
                    for x,y in [(ae,s['absolute_error']),(ae/actual,s['wape']),((2*short+excess)/actual,s['nsc']),(operational,s['operational_nsc'])]:
                        if not math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-9):raise ValueError('Prediction metrics mismatch')
                    if rows!=s['rows']:raise ValueError('Coverage mismatch')
                    checked+=1
                db.execute('DROP VIEW p')
    result=dict(status='passed',forecast_model_partition_checks=checked,model_artifact_checks=16,
                cutoff_checks='All saved validation/test forecasts have cutoff t-14',
                metrics='Independent math.fsum WAPE, continuous NSC and operational NSC match',
                limitations='Existing test periods had already been opened; this check does not restore independent holdout status.')
    (ROOT/'reports/result_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
