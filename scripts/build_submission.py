"""Generate report, figures, dashboard data and compressed fitted models from measured runs."""
import argparse
import html
import json
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LABELS={'pca_ridge':'PCA + Ridge','decision_tree':'Decision Tree','random_forest':'Random Forest',
        'adaboost':'AdaBoost','gradient_boosting':'Gradient Boosting','hist_gradient_boosting':'Histogram Gradient Boosting',
        'xgboost':'XGBoost','lightgbm_l1':'LightGBM L1'}


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n\n'


def render_pdf(markdown,destination):
    from reportlab import rl_config
    rl_config.invariant=1
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,Preformatted,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle('BodyFinal',fontName='Helvetica',fontSize=9,leading=13,spaceAfter=7,splitLongWords=True))
    styles.add(ParagraphStyle('CellFinal',fontName='Helvetica',fontSize=7,leading=9,spaceAfter=0))
    styles['Heading1'].fontSize=19;styles['Heading1'].leading=24
    story=[];lines=markdown.splitlines();i=0
    def fmt(s):
        s=s.replace('−','-').replace('–','-').replace('—','-').replace('×','x').replace('→','->')
        s=html.escape(s)
        s=re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'\1',s)
        return s
    while i<len(lines):
        line=lines[i].strip()
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',c) for c in cells):
                    rows.append([Paragraph(fmt(c),styles['CellFinal']) for c in cells])
                i+=1
            n=len(rows[0]);widths=[490/n]*n
            if n==2:widths=[150,340]
            if n==3:widths=[145,215,130]
            if n==4:widths=[75,95,100,220]
            t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f0e7')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#d9dfd5')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.extend([t,Spacer(1,12)]);continue
        if line.startswith('!['):
            target=re.search(r'\]\(([^)]+)\)',line).group(1)
            path=ROOT/'reports'/target
            if path.exists():
                from PIL import Image as PILImage
                with PILImage.open(path) as im:w,h=im.size
                story.extend([Image(str(path),width=490,height=490*h/w),Spacer(1,10)])
        elif line.startswith('#'):
            if line=='## References':story.append(PageBreak())
            count=len(line)-len(line.lstrip('#'))
            story.append(Paragraph(fmt(line.lstrip('#').strip()),styles['Heading1' if count==1 else 'Heading2' if count==2 else 'Heading3']))
        elif line:
            story.append(Paragraph(fmt(line),styles['BodyFinal']))
        i+=1
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#5a645a'))
        canvas.drawString(50,25,'High-4 | Retail stock planning');canvas.drawRightString(545,25,str(doc.page))
    SimpleDocTemplate(str(destination),pagesize=(595,842),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=42,title='High-4: Retail Stock Planning',author='High-4').build(story,onFirstPage=footer,onLaterPages=footer)


def systematic_appendix(report,figdir):
    text='\n## Appendix A. Complete per-model prediction, calibration and error analysis\n\n'
    text+='All eight final model families appear for both datasets and both scored partitions. Store and sparsity tables show row-level WAPE, not the error of aggregated forecasts. Cohorts come from fitting history. Abbreviations: PCA = PCA + Ridge; DT = Decision Tree; RF = Random Forest; ADA = AdaBoost; GB = Gradient Boosting; HGB = Histogram Gradient Boosting; XGB = XGBoost; LGB = LightGBM L1. Calibration bins are equal-count forecast ranks; comparisons of their means are descriptive, not a fitted recalibration.\n\n'
    abbreviations=['PCA','DT','RF','ADA','GB','HGB','XGB','LGB']
    percent=lambda x:'undefined' if x is None else f'{x:.2%}'
    for name,d in report['datasets'].items():
        keys=list(d['models'])
        for role in ['validation','test']:
            text+=f'### {name.upper()} - {role}\n\n'
            for batch in range(0,8,4):
                fig,axes=plt.subplots(2,2,figsize=(9,5.8))
                for ax,key in zip(axes.flat,keys[batch:batch+4]):
                    daily=d['models'][key]['splits'][role]['analysis']['date']
                    ax.plot([r['actual_units'] for r in daily],label='Actual',color='#234e39',linewidth=1)
                    ax.plot([r['predicted_sales'] for r in daily],label='Forecast',color='#a65035',linewidth=1)
                    ax.set_title(LABELS[key],fontsize=9);ax.set_xlabel('Day index in partition',fontsize=8);ax.set_ylabel('Daily sales total',fontsize=8);ax.tick_params(labelsize=7);ax.legend(fontsize=6)
                fig.suptitle(f'{name.upper()} {role}: every-model daily prediction comparison')
                fig.tight_layout();filename=f'{name}_{role}_all_models_{batch//4+1}.png';fig.savefig(figdir/filename);plt.close(fig)
                text+=f'![{name} {role} daily predictions](figures/{filename})\n\n'
            text+='#### Calibration by model and forecast decile\n\n'
            text+=table(['Model','Bin','Rows','Mean observed','Mean forecast'],[
                [LABELS[key],r['group'],f"{r['rows']:,}",f"{r['actual_mean']:.3f}",f"{r['forecast_mean']:.3f}"]
                for key in keys for r in d['models'][key]['splits'][role]['analysis']['calibration']])
            for dimension,title in [('store_id','Store'),('sparsity','Training zero-sales frequency')]:
                base=d['models'][keys[0]]['splits'][role]['analysis'][dimension]
                text+='#### '+title+' - WAPE for every model\n\n'
                rows=[]
                for r in base:
                    row=[r['group'],f"{r['actual_units']:,.0f}"]
                    for key in keys:
                        match=next(s for s in d['models'][key]['splits'][role]['analysis'][dimension] if s['group']==r['group'])
                        row.append(percent(match['wape']))
                    rows.append(row)
                text+=table(['Group','Observed sales',*abbreviations],rows)
            text+='#### Per-model interpretation\n\n'
            for key in keys:
                s=d['models'][key]['splits'][role]
                low=next(r for r in s['analysis']['volume'] if r['group']=='low')
                worst=max(s['analysis']['store_id'],key=lambda r:r['wape'] if r['wape'] is not None else -1)
                text+=f"{LABELS[key]}: aggregate bias is {s['bias']:+.2%}; low-volume WAPE is {percent(low['wape'])}, contributing {low['absolute_error']/s['absolute_error']:.2%} of total absolute error. Highest store WAPE is {percent(worst['wape'])} at {worst['group']}, contributing {worst['absolute_error']/s['absolute_error']:.2%} of error. These are descriptive group differences; small observed-sales denominators can amplify WAPE without dominating total error. The calibration table shows whether actual means exceed forecasts within particular prediction ranges.\n\n"
    return text


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'models/final_comparison')
    args=parser.parse_args()
    report=json.loads((args.run_dir/'report.json').read_text(encoding="utf-8"))
    if set(report['datasets'])!={'m5','favorita'}:raise ValueError('Both completed datasets required')
    summary='## Measured model comparison\n\nSame 17 predictors and 250,000 shared fitting rows per dataset. These known-period scores are descriptive.\n\n'
    summary+=table(['Model','M5 validation','M5 test','Favorita validation','Favorita test'],[
        [LABELS[key],*[f"{report['datasets'][name]['models'][key]['splits'][role]['wape']:.2%}" for name in ['m5','favorita'] for role in ['validation','test']]] for key in LABELS])
    readme=ROOT/'README.md';body=readme.read_text(encoding='utf-8')
    begin='<!-- GENERATED RESULTS START -->';end='<!-- GENERATED RESULTS END -->'
    block=begin+'\n'+summary+end
    if begin in body:body=body[:body.index(begin)]+block+body[body.index(end)+len(end):]
    else:body=body.replace('## Environment and checks',block+'\n\n## Environment and checks')
    readme.write_text(body,encoding='utf-8')
    (ROOT/'reports/final_comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (ROOT/'dashboard/final-data.js').write_text('// Generated from reports/final_comparison.json.\nwindow.HIGH4_FINAL = '+json.dumps(report,separators=(',',':'),allow_nan=False)+';\n')
    figdir=ROOT/'reports/figures';figdir.mkdir(exist_ok=True)
    methodology=(ROOT/'reports/methodology.md').read_text(encoding="utf-8")
    methodology,_,references=methodology.partition('\n## References\n')
    profile_path=ROOT/'reports/data_profile.json'
    if profile_path.exists():
        profiles=json.loads(profile_path.read_text(encoding="utf-8"))
        eda='### Fitting-period exploration\n\n'+table(['Panel','Rows','Mean sales','Zero rows','99th percentile','Maximum'],[
            [name,f"{p['rows']:,}",f"{p['mean']:.2f}",f"{p['zero_fraction']:.2%}",f"{p['p99']:.2f}",f"{p['maximum']:.2f}"] for name,p in profiles.items()])
        for name,p in profiles.items():
            fig,axes=plt.subplots(1,2,figsize=(9,3))
            axes[0].bar([v['day'] for v in p['weekday']],[v['mean'] for v in p['weekday']],color='#63856b');axes[0].set_xlabel('ISO weekday');axes[0].set_ylabel('Mean observed sales')
            axes[1].plot([v['mean'] for v in p['monthly']],color='#234e39');axes[1].set_xlabel('Month index in fitting period');axes[1].set_ylabel('Mean daily sales')
            fig.suptitle(name.upper()+' | Training-only weekly pattern and temporal scale');fig.tight_layout();fig.savefig(figdir/(name+'_eda.png'));plt.close(fig)
            peak=max(p['weekday'],key=lambda x:x['mean']);low=min(p['weekday'],key=lambda x:x['mean'])
            eda+=f"{name.upper()} has {p['missing']} invalid/missing labels, {p['negative']} negative labels, {p['duplicates']} duplicate keys and {p['series_with_internal_gaps']} series with internal date gaps in the fitting period. Mean sales peak on ISO weekday {peak['day']} ({peak['mean']:.2f}) versus {low['mean']:.2f} on weekday {low['day']}. Monthly means show changes in demand scale and seasonal variation; they do not identify a causal trend. High quantiles and maxima motivate retaining genuine spikes and measuring absolute errors rather than trimming the target.\n\n"
            eda+=f'![{name} training patterns](figures/{name}_eda.png)\n\n'
        methodology=methodology.replace('## 3. Column availability audit',eda+'## 3. Column availability audit')
    text=methodology+'\n\n## 11. Final common-protocol measured results\n\n'
    text+='All training values below are in-sample on the 250,000 fitted rows. Validation and test values score every eligible row in their respective windows. Historical full-training reference results remain separate.\n\n'
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    for name,d in report['datasets'].items():
        text+='### '+('Walmart M5' if name=='m5' else 'Favorita, fixed 40% series scope')+'\n\n'
        keys=list(d['models']); rows=[]
        pca=d['models']['pca_ridge']
        if 'pca_components' in pca:
            text+=f"Training-fitted PCA retains {pca['pca_components']} of 17 components, explaining {pca['pca_explained_variance']:.2%} of the standardized training variance. This criterion is unsupervised and does not guarantee improved forecast accuracy.\n\n"
        for key,m in d['models'].items():
            s=m['splits'];t=s['test']
            rows.append([LABELS[key],*[f"{100*s[role]['wape']:.2f}%" for role in ['training_sample','validation','test']],f"{t['nsc']:.4f}",f"{t['operational_nsc']:.4f}"])
        text+=table(['Model','Train sample','Validation','Test','Test NSC q=y_hat','Operational NSC'],rows)
        text+=table(['Model','Test shortage','Test excess','Fit seconds','Test predict seconds','Model MB'],[
            [LABELS[k],f"{m['splits']['test']['shortage']:,.2f}",f"{m['splits']['test']['excess']:,.2f}",f"{m['training_seconds']:.2f}",f"{m['splits']['test']['inference_seconds']:.2f}",f"{m['model_bytes']/1048576:.3f}"] for k,m in d['models'].items()])
        text+='The preceding shortage/excess totals use continuous q=y_hat. The following operational totals use the fixed quantity rule, nearest integer for M5 and continuous native sales units for Favorita. No test-based cost calibration is applied.\n\n'
        text+=table(['Model','Operational shortage','Operational excess','Operational cost','Operational NSC'],[
            [LABELS[k],f"{m['splits']['test']['operational_shortage']:,.2f}",f"{m['splits']['test']['operational_excess']:,.2f}",f"{2*m['splits']['test']['operational_shortage']+m['splits']['test']['operational_excess']:,.2f}",f"{m['splits']['test']['operational_nsc']:.4f}"] for k,m in d['models'].items()])
        text+=table(['Baseline','Validation WAPE','Test WAPE','Test NSC'],[
            [k.replace('_',' '),f"{v['validation']['wape']:.2%}",f"{v['test']['wape']:.2%}",f"{v['test']['nsc']:.4f}"] for k,v in d['baselines'].items()])
        winner=min(keys,key=lambda k:d['models'][k]['splits']['validation']['wape'])
        costwinner=min(keys,key=lambda k:d['models'][k]['splits']['validation']['nsc'])
        t=d['models'][winner]['splits']['test']
        best_test=min(keys,key=lambda k:d['models'][k]['splits']['test']['wape'])
        text+=f"The lowest validation WAPE is from {LABELS[winner]}; lowest validation continuous NSC is from {LABELS[costwinner]}. The observed lowest test WAPE is {LABELS[best_test]}. These descriptive rankings are not test-informed tuning. For the validation-leading model, test WAPE is {t['wape']:.2%}, mean sales {t['mean_sales']:.2f} and zero-sales fraction {t['zero_fraction']:.2%}.\n\n"
        fig,axes=plt.subplots(1,2,figsize=(10,4.5))
        y=np.arange(len(keys))
        for role,offset,color in [('validation',-.18,'#63856b'),('test',.18,'#a65035')]:
            axes[0].barh(y+offset,[100*d['models'][k]['splits'][role]['wape'] for k in keys],height=.33,label=role,color=color)
        axes[0].set_yticks(y,[LABELS[k] for k in keys],fontsize=7);axes[0].set_xlabel('Series/day WAPE (%)');axes[0].legend(fontsize=7)
        axes[1].scatter([d['models'][k]['training_seconds'] for k in keys],[100*d['models'][k]['splits']['test']['wape'] for k in keys],color='#234e39')
        for k in keys:axes[1].annotate(LABELS[k],[d['models'][k]['training_seconds'],100*d['models'][k]['splits']['test']['wape']],fontsize=6)
        axes[1].set_xlabel('Fit seconds');axes[1].set_ylabel('Test WAPE (%)');fig.suptitle(name.upper()+' | Common recipe, accuracy and efficiency');fig.tight_layout();fig.savefig(figdir/(name+'_comparison.png'));plt.close(fig)
        text+=f'![{name} comparison](figures/{name}_comparison.png)\n\n'
        fig,axes=plt.subplots(2,1,figsize=(10,6))
        for role,ax in zip(['validation','test'],axes):
            daily=d['models'][winner]['splits'][role]['analysis']['date']
            ax.plot([r['actual_units'] for r in daily],label='Actual',color='#234e39');ax.plot([r['predicted_sales'] for r in daily],label=LABELS[winner],color='#a65035');ax.set_title(role+' daily totals');ax.set_ylabel('Sales');ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(figdir/(name+'_predictions.png'));plt.close(fig)
        text+=f'![{name} daily totals](figures/{name}_predictions.png)\n\n'
        text+='Daily-total plots communicate trends; primary WAPE still sums individual row errors.\n\n'
        text+=table(['Model','Low-volume test WAPE','High-volume test WAPE','Low-volume error share'],[
            [LABELS[k],f"{next(r for r in m['splits']['test']['analysis']['volume'] if r['group']=='low')['wape']:.2%}",f"{next(r for r in m['splits']['test']['analysis']['volume'] if r['group']=='high')['wape']:.2%}",f"{next(r for r in m['splits']['test']['analysis']['volume'] if r['group']=='low')['absolute_error']/m['splits']['test']['absolute_error']:.2%}"] for k,m in d['models'].items()])
        groups=t['analysis']['store_id']; worst=max(groups,key=lambda r:r['wape'] if r['wape'] is not None else -1)
        fastest=min(keys,key=lambda k:d['models'][k]['training_seconds']);largest=max(keys,key=lambda k:d['models'][k]['model_bytes'])
        text+=f"For {LABELS[winner]}, the highest store WAPE occurs at store {worst['group']} ({worst['wape']:.2%}), contributing {worst['absolute_error']/t['absolute_error']:.2%} of total absolute error. {LABELS[fastest]} fits fastest; {LABELS[largest]} has the largest serialized artifact. Full per-model store, volume, sparsity, calibration and date summaries are in the dashboard and machine-readable report.\n\n"
        text+='#### Comparisons with simple baselines\n\n'
        for role in ['validation','test']:
            for baseline in ['moving_average','seasonal_naive']:
                b=d['baselines'][baseline][role]
                worse=[LABELS[k] for k in keys if d['models'][k]['splits'][role]['wape']>b['wape']]
                cost_worse=[LABELS[k] for k in keys if d['models'][k]['splits'][role]['nsc']>b['nsc']]
                text+=f"On {role}, {baseline.replace('_',' ')} has WAPE {b['wape']:.2%} and continuous NSC {b['nsc']:.4f}. It beats {', '.join(worse) if worse else 'none of the fitted models'} on WAPE, and {', '.join(cost_worse) if cost_worse else 'none of the fitted models'} on NSC.\n\n"
        if name=='m5':
            text+='The moving average therefore outperforms PCA + Ridge and AdaBoost on test WAPE. Decision Tree is only marginally better than that baseline, so its complexity brings little measured accuracy benefit in this run. LightGBM improves forecast WAPE but its continuous stock cost is worse than the moving average, reinforcing that forecasting and stocking are different objectives.\n\n'
        else:
            low=next(r for r in d['models']['adaboost']['splits']['test']['analysis']['volume'] if r['group']=='low')
            text+=f"Seasonal naive outperforms AdaBoost and Gradient Boosting on test WAPE and also beats XGBoost on continuous NSC. Its validation WAPE also beats XGBoost. Favorita AdaBoost's low-volume test WAPE is {low['wape']:.2%}: absolute error {low['absolute_error']:,.2f} divided by actual sales {low['actual_units']:,.2f}. Mean forecast is {low['predicted_sales']/low['rows']:.2f}, versus mean observed sales {low['mean_sales']:.2f}; bias is {low['bias']:+.2%}. Thus this is substantial overforecasting amplified by a small denominator, not merely an innocuous percentage artifact. This group contributes {low['absolute_error']/d['models']['adaboost']['splits']['test']['absolute_error']:.2%} of AdaBoost's total error. A shared weak-learner/reweighting recipe can struggle across highly heterogeneous target scales, but this run does not isolate a causal mechanism.\n\n"
        # Models are packaged without raw labels or prediction files.
        dest=ROOT/'models/final';dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(dest/(name+'_models.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for m in d['models'].values():z.write(args.run_dir/m['artifact'],arcname=m['artifact'])
    text+='## 12. Earlier experiments and practical conclusions\n\n'
    text+='The full-data 21-feature M5 reference scored 59.94% full-training WAPE, 64.64% validation and 60.06% test. Its separate development ensemble Round 3 scored 63.41% latest validation and 62.93% pooled across six earlier folds, but has no final test score. The 21-feature full-training Favorita transfer model scored 17.72% training, 14.37% validation and 14.32% test. The earlier Favorita model suite and M5 three-origin budget benchmark use different settings and are supplementary. See experiments.md for each source and scope.\n\n'
    text+='Forecast accuracy and stock cost can rank models differently under asymmetric shortage costs. High M5 WAPE reflects sparse low-scale observations and residual model error; the project does not claim a proven error floor or corrupt source. A better-aggregated second dataset is supporting evidence of useful learning, not proof of superiority at equal grain. The final deliverable supplies both y_hat and q, cost totals, exact dates, eligible/excluded counts, all-model analysis and reproducible model artifacts.\n'
    text+='\n### Objective functions, underforecasting and inventory cost\n\n'
    m5=report['datasets']['m5']['models']['lightgbm_l1']['splits']['test']
    text+=f"M5 LightGBM's total forecast bias is {m5['bias']:+.2%}, consistent with daily curves sitting substantially below observed totals. Shortage is {m5['shortage']:,.2f} versus excess {m5['excess']:,.2f}. LightGBM, XGBoost and Histogram Gradient Boosting minimize absolute-error objectives here, which target a conditional median in the ideal population setting. On skewed, zero-heavy demand a median can be below the mean, so good absolute-error accuracy can coexist with net underforecasting. This objective-based explanation is consistent with the evidence, not a controlled causal comparison.\n\n"
    text+='Decision Tree and Random Forest use squared-error criteria and mean-valued leaves; conventional Gradient Boosting uses Huber loss, whose solution balances quadratic and linear residual penalties. AdaBoost.R2 uses its configured linear loss in example reweighting and a weighted-median ensemble prediction; it is not equivalent to fitting the same global L1 objective as LightGBM. PCA + Ridge fits penalized squared error. Architectures, regularization, sampling and capacity also differ, so loss alone cannot explain every ranking. Random Forest has lower continuous NSC than the WAPE-leading LightGBM on both final test panels under the chosen 2:1 costs.\n\n'
    text+='The one-period newsvendor optimum under those weights is the conditional 2/3 demand quantile. None of the final common-recipe point models explicitly trains to that quantile; nearest rounding does not make an L1 point model cost-optimal. The earlier reference-only quantile calibration is a separate development experiment. Consequently the final stock results benchmark fixed decisions and do not establish optimal stocking cost.\n\n'
    text+='### Baseline definitions\n\nSeasonal naive predicts observed sales at t-14, preserving weekday and satisfying the lead-time rule. Moving average uses the observed sales mean over t-41 through t-14 inclusive, a 28-calendar-day window. Missing lag/mean values fall back to the series mean fitted using labels through the fixed training cutoff. The per-series-average baseline always uses that fitted mean. No validation or test outcomes enter those fitted means; permitted earlier observations can update rolling features after passing t-14.\n\n'
    text+=systematic_appendix(report,figdir)
    text+='\n## References\n'+references
    (ROOT/'reports/final_report.md').write_text(text)
    render_pdf(text,ROOT/'reports/final_report.pdf')
    results=ROOT/'results';results.mkdir(exist_ok=True)
    with zipfile.ZipFile(results/'final_forecasts.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in report['datasets']:
            path=args.run_dir/(name+'_test_predictions.parquet')
            z.write(path,arcname=path.name)
    manifest={}
    import hashlib
    for path in [*(ROOT/'models/final').glob('*.zip'),results/'final_forecasts.zip']:
        manifest[path.relative_to(ROOT).as_posix()]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
    (results/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Generated final report, PDF, figures, dashboard bundle and fitted-model archives')


if __name__=='__main__':main()
