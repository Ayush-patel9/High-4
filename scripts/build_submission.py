"""Generate report, figures, dashboard data and compressed fitted models from measured runs."""
import argparse
import html
import json
import re
import zipfile
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LABELS={'pca_ridge':'PCA + Ridge','decision_tree':'Decision Tree','random_forest':'Random Forest',
        'adaboost':'AdaBoost','gradient_boosting':'Gradient Boosting','hist_gradient_boosting':'Histogram Gradient Boosting',
        'xgboost':'XGBoost','lightgbm_l1':'LightGBM L1'}


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n\n'


def explained_table(title, explanation, headers, rows):
    return f"**Table. {title}.** {explanation}\n\n" + table(headers, rows)


def number_report_tables(markdown):
    number = 0

    def caption(match):
        nonlocal number
        number += 1
        return f"**Table {number}. "

    numbered = re.sub(r"^\*\*Table\. ", caption, markdown, flags=re.MULTILINE)
    tables = re.findall(r"^\|[ :|-]+\|$", markdown, flags=re.MULTILINE)
    if len(tables) != number:
        raise ValueError(f"Found {len(tables)} tables and {number} explanations.")
    return numbered


def render_pdf(markdown, destination):
    from PIL import Image as PILImage
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak,
    )

    rl_config.invariant = 1
    green = colors.HexColor("#234e39")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("BodyFinal", fontName="Helvetica", fontSize=10,
                              leading=14, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle("CellFinal", fontName="Helvetica", fontSize=8.3, leading=11))
    styles.add(ParagraphStyle("CaptionFinal", parent=styles["BodyFinal"], fontSize=9.3,
                              leading=12.5, spaceBefore=6))
    styles.add(ParagraphStyle("TableCaption", parent=styles["BodyFinal"], fontSize=9.3,
                              leading=12.5, spaceBefore=6, keepWithNext=True))
    styles["Heading1"].fontSize = 25
    styles["Heading1"].leading = 30
    for heading in ("Heading1", "Heading2", "Heading3"):
        styles[heading].textColor = green

    def fmt(line):
        line = line.translate(str.maketrans({"−": "-", "–": "-", "—": "-", "×": "x", "→": ">"}))
        line = html.escape(line)
        line = re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)",
                      r'<link href="\2" color="#234e39"><u>\1</u></link>', line)
        line = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", line)
        return re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', line)

    story = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[:\- ]+", cell) for cell in cells):
                    rows.append([Paragraph(fmt(cell), styles["CellFinal"]) for cell in cells])
                i += 1
            n = len(rows[0])
            widths = [490 / n] * n
            if n == 2:
                widths = [150, 340]
            elif n == 3:
                widths = [136, 115, 239] if rows[0][0].text == "Earlier experiment" else [145, 215, 130]
            elif n == 4 and rows[0][0].text == "Dataset":
                widths = [64, 106, 108, 212]
            elif n == 10 and rows[0][0].text == "Group":
                widths = [64, 82] + [43] * 8
            elif n >= 4:
                widths = [118] + [372 / (n - 1)] * (n - 1)
            grid = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            grid.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0e7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), .3, colors.HexColor("#d9dfd5")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            if n == 10 and rows[0][0].text == "Group":
                grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 3),
                                          ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            story.extend([grid, Spacer(1, 9)])
            continue
        if line.startswith("!["):
            target = re.search(r"\]\(([^)]+)\)", line).group(1)
            path = ROOT / "reports" / target
            with PILImage.open(path) as picture:
                w, h = picture.size
            figure = [Image(str(path), width=490, height=490 * h / w)]
            caption = i + 1
            while caption < len(lines) and not lines[caption].strip():
                caption += 1
            if caption < len(lines) and lines[caption].startswith("**Figure "):
                figure.append(Paragraph(fmt(lines[caption]), styles["CaptionFinal"]))
                i = caption
            story.append(KeepTogether(figure))
        elif line.startswith("#"):
            count = len(line) - len(line.lstrip("#"))
            heading = line.lstrip("#").strip()
            new_page = heading.startswith(("Archive.", "Why the error stayed high", "Appendix A."))
            new_page = new_page or heading in {"M5 - test", "FAVORITA - validation", "FAVORITA - test"}
            if new_page:
                story.append(PageBreak())
            story.append(Paragraph(fmt(heading), styles[f"Heading{min(count, 3)}"]))
        elif re.match(r"^\*\*Table \d+\.", line):
            story.append(Paragraph(fmt(line), styles["TableCaption"]))
        elif line.startswith("- "):
            story.append(Paragraph(fmt(line[2:]), styles["BodyFinal"], bulletText="•"))
        elif line:
            story.append(Paragraph(fmt(line), styles["BodyFinal"]))
        i += 1

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(green)
        canvas.drawString(50, 25, "High-4 | Retail Stock Planning")
        canvas.drawRightString(545, 25, str(doc.page))

    SimpleDocTemplate(
        str(destination), pagesize=(595, 842), leftMargin=50, rightMargin=50,
        topMargin=42, bottomMargin=42, title="High-4: Retail Stock Planning", author="High-4",
    ).build(story, onFirstPage=footer, onLaterPages=footer)


def appendix_figure_notes(role, models, keys):
    """Describe the peak shown in one four-model group of daily curves."""
    daily = models[keys[0]]["splits"][role]["analysis"]["date"]
    peak_index = max(range(len(daily)), key=lambda index: daily[index]["actual_units"])
    peak = daily[peak_index]
    level = peak["actual_units"]
    predictions = {
        key: models[key]["splits"][role]["analysis"]["date"][peak_index]["predicted_sales"]
        for key in keys
    }
    nearest = min(predictions, key=lambda key: abs(predictions[key] - level))
    below = sum(value < level for value in predictions.values())
    return (
        f"Plotting these models on the same dates shows how they respond to daily peaks. "
        f"On {peak['group']}, the highest recorded day in this {role} window, "
        f"{below} of the {len(keys)} models forecast less than the {level:,.0f} units recorded. "
        f"{LABELS[nearest]} was closest on that day at {predictions[nearest]:,.0f} units. "
        "This is a comparison of daily totals. The tables score errors on individual sales rows."
    )


def systematic_appendix(report, figdir, *, redraw_figures):
    if redraw_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    figure_number = 0
    text='\n## Appendix A. Complete per-model prediction, calibration and error analysis\n\n'
    text+='All eight final model families appear for both datasets and both scored partitions. Store and sparsity tables show row-level WAPE, not the error of aggregated forecasts. Cohorts come from fitting history. Abbreviations: PCA = PCA + Ridge; DT = Decision Tree; RF = Random Forest; ADA = AdaBoost; GB = Gradient Boosting; HGB = Histogram Gradient Boosting; XGB = XGBoost; LGB = LightGBM L1. Calibration bins are equal-count forecast ranks; comparisons of their means are descriptive, not a fitted recalibration.\n\n'
    abbreviations=['PCA','DT','RF','ADA','GB','HGB','XGB','LGB']
    percent=lambda x:'undefined' if x is None else f'{x:.2%}'
    for name,d in report['datasets'].items():
        keys=list(d['models'])
        for role in ['validation','test']:
            text+=f'### {name.upper()} - {role}\n\n'
            for batch in range(0, len(keys), 4):
                shown = keys[batch:batch + 4]
                filename = f"{name}_{role}_all_models_{batch // 4 + 1}.png"
                if redraw_figures:
                    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8))
                    for ax, key in zip(axes.flat, shown, strict=True):
                        daily = d["models"][key]["splits"][role]["analysis"]["date"]
                        ax.plot([r["actual_units"] for r in daily], label="Actual", color="#234e39", linewidth=1)
                        ax.plot([r["predicted_sales"] for r in daily], label="Forecast", color="#a65035", linewidth=1)
                        ax.set_title(LABELS[key], fontsize=9)
                        ax.set_xlabel("Day index in partition", fontsize=8)
                        ax.set_ylabel("Daily sales total", fontsize=8)
                        ax.tick_params(labelsize=7)
                        ax.legend(fontsize=6)
                    fig.suptitle(f"{name.upper()} {role}: every-model daily prediction comparison")
                    fig.tight_layout()
                    fig.savefig(figdir / filename)
                    plt.close(fig)
                figure_number += 1
                panel = "Walmart M5" if name == "m5" else "Favorita"
                caption = appendix_figure_notes(role, d["models"], shown)
                text += f"![{panel} {role} daily predictions](figures/{filename})\n\n"
                text += f"**Figure A{figure_number}. {panel} {role}, group {batch // 4 + 1}.** {caption}\n\n"
            text+='#### Calibration by model and forecast decile\n\n'
            part = f"{panel} {role}"
            text += explained_table(f"{part} forecasts by size",
                "We group every model's predictions from smallest to largest to see where it tends to predict too much or too little. "
                "Compare mean observed sales and mean forecast within each group. The row counts show how much evidence supports each comparison.",
                ['Model','Bin','Rows','Mean observed','Mean forecast'],[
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
                if dimension == "store_id":
                    explanation = (
                        "We show each store separately to check whether a good overall score hides local problems. "
                        "Read across a row to compare models on the same store. Use observed sales to judge the scale behind its percentage."
                    )
                else:
                    explanation = (
                        "We grouped series by how often they sold nothing during training to see which models handle intermittent sales. "
                        "Read across each row for a fair comparison within the same group. The observed-sales column gives the error denominator."
                    )
                text += explained_table(f"{part} error by {title.lower()}", explanation,
                                        ['Group','Observed sales',*abbreviations], rows)
            text += "#### Where each model has difficulty\n\n"
            rows = []
            for key in keys:
                scores = d["models"][key]["splits"][role]
                low = next(row for row in scores["analysis"]["volume"] if row["group"] == "low")
                worst = max(scores["analysis"]["store_id"], key=lambda row: row["wape"] if row["wape"] is not None else -1)
                total_error = scores["absolute_error"]
                rows.append([
                    LABELS[key], f"{scores['bias']:+.2%}", percent(low["wape"]),
                    percent(low["absolute_error"] / total_error if total_error else None),
                    f"{worst['group']} ({percent(worst['wape'])})",
                    percent(worst["absolute_error"] / total_error if total_error else None),
                ])
            text += explained_table(f"{part} concentration of forecast error",
                "Overall bias shows whether a model over- or underforecasts total sales. We pair each difficult group's WAPE with its share of all error "
                "so a large percentage on a small group does not dominate the diagnosis.",
                ["Model", "Overall bias", "Low-volume WAPE", "Low-volume error share",
                           "Highest-WAPE store", "Store error share"], rows)
            text += (
                "The percentage of all error helps put high group WAPE in context. "
                "A group with few sales can have high WAPE and still contribute little to the total miss. "
                "The calibration table shows which forecast ranges are systematically high or low.\n\n"
            )
    return text



def write_report(report, *, redraw_figures=False):
    """Render the submission from measured summaries, without accessing raw data."""
    if redraw_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        import numpy as np

    figdir=ROOT/'reports/figures';figdir.mkdir(exist_ok=True)
    methodology=(ROOT/'reports/methodology.md').read_text(encoding="utf-8")
    narrative=(ROOT/'reports/report_interpretation.md').read_text(encoding="utf-8")
    _, *marked = re.split(r"^<!-- ([a-z0-9_]+) -->\s*$", narrative, flags=re.MULTILINE)
    notes = dict(zip(marked[::2], (part.strip() for part in marked[1::2]), strict=True))
    profile_path=ROOT/'reports/data_profile.json'
    if profile_path.exists():
        profiles=json.loads(profile_path.read_text(encoding="utf-8"))
        eda = '### Fitting-period exploration\n\n' + explained_table("Sales scale during fitting",
            "We measured the training records before judging how hard each panel would be to forecast. Compare mean and zero-sales share to see typical demand, "
            "and the 99th percentile and maximum to understand how large the busiest days can be.",
            ['Panel','Rows','Mean sales','Zero rows','99th percentile','Maximum'],[
            [name,f"{p['rows']:,}",f"{p['mean']:.2f}",f"{p['zero_fraction']:.2%}",f"{p['p99']:.2f}",f"{p['maximum']:.2f}"] for name,p in profiles.items()])
        eda += explained_table("Checks on the training records",
                               "We counted data problems before fitting so incorrect labels or duplicate sales could not inflate results. "
                               "A zero here means the fitting panel passed that check. Recorded days with zero sales remain valid observations.",
                               ["Panel", "Invalid / missing labels", "Negative labels", "Duplicate keys", "Series with date gaps"], [
            [name, p["missing"], p["negative"], p["duplicates"], p["series_with_internal_gaps"]]
            for name, p in profiles.items()
        ])
        for name,p in profiles.items():
            if redraw_figures:
                fig,axes=plt.subplots(1,2,figsize=(9,3))
                axes[0].bar([v['day'] for v in p['weekday']],[v['mean'] for v in p['weekday']],color='#63856b');axes[0].set_xlabel('ISO weekday');axes[0].set_ylabel('Mean observed sales')
                axes[1].plot([v['mean'] for v in p['monthly']],color='#234e39');axes[1].set_xlabel('Month index in fitting period');axes[1].set_ylabel('Mean daily sales')
                fig.suptitle(name.upper()+' | Training-only weekly pattern and temporal scale');fig.tight_layout();fig.savefig(figdir/(name+'_eda.png'));plt.close(fig)
            eda += f"![{name} training patterns](figures/{name}_eda.png)\n\n{notes[name+'_eda']}\n\n"
        methodology=methodology.replace('## 3. Column availability audit',eda+'## 3. Column availability audit')
    text=methodology+'\n\n## 11. Final common-protocol measured results\n\n'
    text+=("Training WAPE uses the 250,000 fitted rows. Validation and test score every eligible row. "
           "Val. and Test NSC use q = y_hat, and Op. Test NSC uses the documented operational quantity rule. "
           "Full-training reference results are documented in the archive.\n\n")
    if redraw_figures:
        plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    for name,d in report['datasets'].items():
        panel = "Walmart M5" if name == "m5" else "Favorita"
        text += f"### {panel}" + (", fixed 40% series scope" if name == "favorita" else "") + "\n\n"
        keys=list(d['models']); rows=[]
        pca=d['models']['pca_ridge']
        if 'pca_components' in pca:
            text+=f"Training-fitted PCA retains {pca['pca_components']} of 17 components, explaining {pca['pca_explained_variance']:.2%} of the standardized training variance. This criterion is unsupervised and does not guarantee improved forecast accuracy.\n\n"
        for key,m in d['models'].items():
            s=m['splits'];t=s['test']
            rows.append([LABELS[key],*[f"{100*s[role]['wape']:.2f}%" for role in ['training_sample','validation','test']],f"{s['validation']['nsc']:.4f}",f"{t['nsc']:.4f}",f"{t['operational_nsc']:.4f}"])
        text += explained_table(f"{panel} accuracy and stocking cost",
            "We show training, validation and test error together to distinguish fitted performance from performance on later dates. "
            "Compare the cost columns separately. The model that predicts sales most accurately can still leave expensive shortages.",
            ['Model','Train WAPE','Val. WAPE','Test WAPE','Val. NSC','Test NSC','Op. Test NSC'],rows)
        text += explained_table(f"{panel} stock errors and computing effort",
            "We break the stocking result into units short and units left over so the reader can see which matters under the 2:1 cost rule. "
            "The time and file-size columns show what each model cost to fit, run and store in this experiment.",
            ['Model','Test shortage','Test excess','Fit seconds','Test predict seconds','Model MiB'],[
            [LABELS[k],f"{m['splits']['test']['shortage']:,.2f}",f"{m['splits']['test']['excess']:,.2f}",f"{m['training_seconds']:.2f}",f"{m['splits']['test']['inference_seconds']:.2f}",f"{m['model_bytes']/1048576:.3f}"] for k,m in d['models'].items()])
        text+='The preceding shortage/excess totals use continuous q=y_hat. The following operational totals use the fixed quantity rule, nearest integer for M5 and continuous native sales units for Favorita. No test-based cost calibration is applied.\n\n'
        quantity_reason = (
            "Rounding to whole units can change which model produces the lowest cost."
            if name == "m5" else "Family sales allow fractions, so the fixed quantity rule preserves the continuous forecast."
        )
        text += explained_table(f"{panel} quantities under the fixed stocking rule",
            "We score the quantities used for stocking separately from the continuous forecasts. " + quantity_reason
            + " Use total cost for the measured volume and normalized cost for comparison across rules.",
            ['Model','Operational shortage','Operational excess','Operational cost','Operational NSC'],[
            [LABELS[k],f"{m['splits']['test']['operational_shortage']:,.2f}",f"{m['splits']['test']['operational_excess']:,.2f}",f"{2*m['splits']['test']['operational_shortage']+m['splits']['test']['operational_excess']:,.2f}",f"{m['splits']['test']['operational_nsc']:.4f}"] for k,m in d['models'].items()])
        text += explained_table(f"{panel} simple benchmarks",
            "We tested rules a store could apply without fitting a machine-learning model. "
            "Compare these scores with the fitted models on the same dates to see whether extra complexity helps accuracy, stock cost, or both.",
            ['Baseline','Validation WAPE','Test WAPE','Test NSC'],[
            [k.replace('_',' '),f"{v['validation']['wape']:.2%}",f"{v['test']['wape']:.2%}",f"{v['test']['nsc']:.4f}"] for k,v in d['baselines'].items()])
        winner=min(keys,key=lambda k:d['models'][k]['splits']['validation']['wape'])
        costwinner=min(keys,key=lambda k:d['models'][k]['splits']['validation']['nsc'])
        t=d['models'][winner]['splits']['test']
        best_test=min(keys,key=lambda k:d['models'][k]['splits']['test']['wape'])
        text+=f"The lowest validation WAPE is from {LABELS[winner]}; lowest validation continuous NSC is from {LABELS[costwinner]}. The observed lowest test WAPE is {LABELS[best_test]}. These descriptive rankings are not test-informed tuning. For the validation-leading model, test WAPE is {t['wape']:.2%}, mean sales {t['mean_sales']:.2f} and zero-sales fraction {t['zero_fraction']:.2%}.\n\n"
        if redraw_figures:
            fig,axes=plt.subplots(1,2,figsize=(10,4.5))
            y=np.arange(len(keys))
            for role,offset,color in [('validation',-.18,'#63856b'),('test',.18,'#a65035')]:
                axes[0].barh(y+offset,[100*d['models'][k]['splits'][role]['wape'] for k in keys],height=.33,label=role,color=color)
            axes[0].set_yticks(y,[LABELS[k] for k in keys],fontsize=7);axes[0].set_xlabel('Series/day WAPE (%)');axes[0].legend(fontsize=7)
            axes[1].scatter([d['models'][k]['training_seconds'] for k in keys],[100*d['models'][k]['splits']['test']['wape'] for k in keys],color='#234e39')
            short_labels = {"hist_gradient_boosting": "Hist. Boost"}
            max_fit = max(model["training_seconds"] for model in d["models"].values())
            for key in keys:
                model = d["models"][key]
                seconds = model["training_seconds"]
                wape = 100 * model["splits"]["test"]["wape"]
                near_right = seconds >= 0.8 * max_fit
                dy = -10 if key in {"lightgbm_l1", "decision_tree"} else 6
                axes[1].annotate(
                    short_labels.get(key, LABELS[key]), (seconds, wape),
                    xytext=(-5 if near_right else 5, dy), textcoords="offset points",
                    ha="right" if near_right else "left", va="center", fontsize=7,
                )
            axes[1].margins(x=.08, y=.12)
            axes[1].set_xlabel("Fit seconds")
            axes[1].set_ylabel("Test WAPE (%)")
            fig.suptitle(name.upper() + " | Common recipe, accuracy and efficiency")
            fig.tight_layout()
            fig.savefig(figdir / (name + "_comparison.png"))
            plt.close(fig)
        comparison_note = notes[name + "_comparison"].format(
            lightgbm_fit=d["models"]["lightgbm_l1"]["training_seconds"],
            hist_fit=d["models"]["hist_gradient_boosting"]["training_seconds"],
            forest_fit=d["models"]["random_forest"]["training_seconds"],
        )
        text += f"![{name} comparison](figures/{name}_comparison.png)\n\n{comparison_note}\n\n"
        if redraw_figures:
            fig,axes=plt.subplots(2,1,figsize=(10,6))
            for role,ax in zip(['validation','test'],axes):
                daily=d['models'][winner]['splits'][role]['analysis']['date']
                days = [date.fromisoformat(row["group"]) for row in daily]
                ax.plot(days, [row["actual_units"] for row in daily], label="Actual", color="#234e39")
                ax.plot(days, [row["predicted_sales"] for row in daily], label=LABELS[winner], color="#a65035")
                locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
                ax.set_title(role.capitalize() + " daily totals")
                ax.set_ylabel("Sales units")
                ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(figdir / (name + "_predictions.png"))
            plt.close(fig)
        text+=f'![{name} daily totals](figures/{name}_predictions.png)\n\n{notes[name+'_predictions']}\n\n'
        text += explained_table(f"{panel} error for low- and high-volume series",
            "We split series using their average sales in training to see where forecast difficulty changes with volume. "
            "The error-share column shows whether the low-volume group accounts for much of the total miss even when its WAPE looks large.",
            ['Model','Low-volume test WAPE','High-volume test WAPE','Low-volume error share'],[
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
    audit = json.loads((ROOT / "reports/m5_repetition_audit.json").read_text(encoding="utf-8"))
    if redraw_figures:
        from audit_m5_repetition import plot
        plot(audit, figdir / "m5_repetition.png")
    buckets = {bucket["bucket"]: bucket for bucket in audit["actual_sales_buckets"]}
    peak = buckets["ten_plus"]
    text += notes["repeat_audit"].format(
        rows=audit["rows"], **audit["repetition"],
        peak_rows=peak["row_share"], peak_error=peak["share_of_error"],
        peak_shortage=peak["short_units"] / peak["absolute_error"],
        zero_error=buckets["zero"]["share_of_error"], zero_rows=audit["zero_sales_share"],
        repeat_wape=audit["repeat_wape"], moving_average_wape=audit["moving_average_wape"],
        reference_wape=audit["reference"]["wape"], mae=audit["reference"]["mae"],
        mean_sales=audit["mean_sales"], underforecast=-audit["reference"]["bias_ratio"],
    ) + "\n\n"
    text+='\n### Objective functions, underforecasting and inventory cost\n\n'
    m5=report['datasets']['m5']['models']['lightgbm_l1']['splits']['test']
    text+=f"M5 LightGBM's total forecast bias is {m5['bias']:+.2%}, consistent with daily curves sitting substantially below observed totals. Shortage is {m5['shortage']:,.2f} versus excess {m5['excess']:,.2f}. LightGBM, XGBoost and Histogram Gradient Boosting minimize absolute-error objectives here, which target a conditional median in the ideal population setting. On skewed, zero-heavy demand a median can be below the mean, so good absolute-error accuracy can coexist with net underforecasting. This objective-based explanation is consistent with the evidence, not a controlled causal comparison.\n\n"
    text+='Decision Tree and Random Forest use squared-error criteria and mean-valued leaves; conventional Gradient Boosting uses Huber loss, whose solution balances quadratic and linear residual penalties. AdaBoost.R2 uses its configured linear loss in example reweighting and a weighted-median ensemble prediction; it is not equivalent to fitting the same global L1 objective as LightGBM. PCA + Ridge fits penalized squared error. Architectures, regularization, sampling and capacity also differ, so loss alone cannot explain every ranking. Random Forest has lower continuous NSC than the WAPE-leading LightGBM on both final test panels under the chosen 2:1 costs.\n\n'
    text+='The one-period newsvendor optimum under those weights is the conditional 2/3 demand quantile. None of the final common-recipe point models explicitly trains to that quantile; nearest rounding does not make an L1 point model cost-optimal. The earlier reference-only quantile calibration is a separate development experiment. Consequently the final stock results benchmark fixed decisions and do not establish optimal stocking cost.\n\n'
    text += notes["end_matter"] + "\n"
    text += systematic_appendix(report, figdir, redraw_figures=redraw_figures)
    text = number_report_tables(text).rstrip() + "\n"
    (ROOT / "reports" / "final_report.md").write_text(text, encoding="utf-8")
    render_pdf(text, ROOT / "reports" / "3_High-4.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "models/final_comparison")
    parser.add_argument("--report-only", action="store_true",
                        help="Use the committed summary and figures to rebuild only the Markdown and PDF.")
    parser.add_argument("--redraw-figures", action="store_true",
                        help="Also regenerate figures from the committed measures in report-only mode.")
    args = parser.parse_args()
    report_path = ROOT / "reports" / "final_comparison.json" if args.report_only else args.run_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if set(report["datasets"]) != {"m5", "favorita"}:
        raise ValueError("Both completed datasets required")
    if args.report_only:
        write_report(report, redraw_figures=args.redraw_figures)
        return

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
    write_report(report, redraw_figures=True)
    dest = ROOT / "models" / "final"
    dest.mkdir(exist_ok=True)
    for name, dataset in report["datasets"].items():
        with zipfile.ZipFile(dest / (name + "_models.zip"), "w", zipfile.ZIP_DEFLATED) as archive:
            for model in dataset["models"].values():
                artifact = model["artifact"]
                archive.write(args.run_dir / artifact, arcname=artifact)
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
