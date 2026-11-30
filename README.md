# High-4: How Many Should We Stock?

Daily retail forecasting and stock planning with a 14-day information cutoff. The project compares **eight model families on Walmart M5 and Favorita Stores daily data**, reports WAPE and normalized stocking cost, and provides an interactive results dashboard.

## Start here

- [Final report (PDF)](reports/3_High-4.pdf) and [editable report](reports/final_report.md)
- [Interactive dashboard](dashboard/index.html), including both datasets, all eight models, baselines, costs and three systematic analyses
- [Experiment catalog](reports/experiments.md), with separate earlier reference/ensemble/transfer configurations
- [Machine-readable results](reports/final_comparison.json) and [independent result verification](reports/result_verification.json)
- [Saved test forecasts](results/final_forecasts.zip), including y_hat and q for every model and eligible series/day
- [Fitted M5 models](models/final/m5_models.zip) and [fitted Favorita models](models/final/favorita_models.zip)

**Evaluation status:** both test periods were opened in earlier diagnostics. The final fixed-recipe comparison uses those known periods and is descriptive, not a new blind test. No search on test outcomes is performed in the final run. Read the report's evaluation-history limitations before interpreting rankings.

## Run the interface

The dashboard works by opening `dashboard/index.html` directly in a browser. Its bundled data are generated from the measured results, so no dataset download or model fit is needed to inspect them. Alternatively:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000/dashboard/>. Select a dataset, partition, model and error group. The final page shows all-model scores, stocking costs, daily predictions, efficiency, calibration and CSV export. The Experiments page includes earlier runs; M5 diagnostics retains the original reference views. Figures aggregate daily totals for readability, while WAPE always sums series/day errors.

## Run a live forecast

Use Python 3.12. From the repository root:

```sh
python -m pip install -r requirements-live.txt
python scripts/serve_dashboard.py
```

Open <http://127.0.0.1:8765/dashboard/forecast.html>. Choose the Walmart product model for whole-item sales or the Favorita family model for family sales. Pick a forecast date and paste or upload dates and sales for a single product or family at one store. Use one line per date, like `2026-11-16,7`, with an optional `date,sales` header. The **Use example sales** button fills a synthetic history for the selected date and model.

Include the 56 days through the displayed sales cutoff when available. The cutoff is 14 days before the target date. The model accepts data gaps, and an explicit zero indicates a day with no sales. It also uses the sale 364 days before the target date if supplied. The service rejects duplicates, invalid sales and dates later than the cutoff.

The program uses the exact saved LightGBM model and the same feature definitions for each dataset. The result shows estimated sales and the fixed stock quantity, rounded to the nearest unit for Walmart and left in family sales units for Favorita. Download either result as CSV. The local server uses the bundled models and your input, with no dataset download or training step. The file-only dashboard still displays saved results.

<!-- GENERATED RESULTS START -->
## Measured model comparison

Same 17 predictors and 250,000 shared fitting rows per dataset. These known-period scores are descriptive.

| Model | M5 validation | M5 test | Favorita validation | Favorita test |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 76.25% | 65.34% | 21.79% | 17.71% |
| Decision Tree | 76.12% | 65.07% | 16.93% | 16.74% |
| Random Forest | 74.45% | 63.35% | 15.45% | 15.06% |
| AdaBoost | 82.80% | 68.39% | 24.77% | 23.43% |
| Gradient Boosting | 72.94% | 64.31% | 21.57% | 20.07% |
| Histogram Gradient Boosting | 66.47% | 60.40% | 16.00% | 15.63% |
| XGBoost | 68.32% | 61.85% | 18.79% | 18.61% |
| LightGBM L1 | 66.15% | 60.38% | 15.38% | 14.81% |

<!-- GENERATED RESULTS END -->

## Environment and checks

Use Python 3.12 and the pinned package versions. Node.js 24 is used for dashboard logic tests.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
node tests/dashboard_benchmarks.test.cjs
node tests/dashboard_final.test.cjs
```

For report regeneration also install `requirements-report.txt`. Tests cover temporal cutoffs, future-sales perturbation, missing-date lag alignment, retained embargo context, metric precision, fractional quantities, model artifacts and dashboard controls. Generated-data assertions reconcile group totals and score identities.

## Dataset scope and source

| Panel | Selected scope | Dates | Test dates | Test rows |
| --- | --- | --- | --- | ---: |
| M5 `m5_1D` | CA FOODS_3, 823 products, four stores | 2012-01-01 to 2016-06-19 | 2016-01-09 to 2016-06-19, 163 days | 535,781 eligible; 702 excluded across five series |
| Favorita `favorita_stores_1D` | Fixed 632 of 1,579 store/family series, about 40% | 2013-01-01 to 2017-08-15 | 2017-02-28 to 2017-08-15, 169 days | 106,808; none excluded |

Both use 1D sources from [AutoGluon FEV](https://huggingface.co/datasets/autogluon/fev_datasets). The preparation scripts verify source checksums. M5 is product/store demand; Favorita is family/store sales with fractional units. Different aggregation, zeros and dates mean their percentages are not directly comparable as dataset quality scores. Source licensing and original citations remain those of the upstream datasets. Raw source files are not committed.

To download and verify both source files without expanding the full M5 panel:

```powershell
python scripts/prepare_m5_development.py
python scripts/fetch_fev_favorita_1d.py
```

The M5 command also creates development-only splits for earlier experiments. Both upstream array files contain the full timeline; downloading them transports test bytes. The final evaluator intentionally opens the test period, while development scripts retain their input-date guards.

## Reproduce the final comparison

To rebuild the submission PDF from the committed results and figures without fitting models or reopening the source data, install `requirements-report.txt` and run:

```sh
python scripts/build_submission.py --report-only
```

To reproduce the underlying comparison and rebuild every artifact from a fresh evaluation, run:

```powershell
python scripts/run_final_comparison.py --output-dir models/final_comparison_reproduction
python -m pip install -r requirements-report.txt
python scripts/profile_retail_data.py
python scripts/build_submission.py --run-dir models/final_comparison_reproduction
python scripts/verify_final_results.py --run-dir models/final_comparison_reproduction
python scripts/build_experiment_catalog.py
```

Choose a fresh output directory. The final run uses the same 17 features and eight fixed model settings for both datasets, with the same deterministic 250,000-row fitting cap. Training values in its tables are in-sample on those fitted rows. Validation and test use complete eligible partitions. Run times depend on hardware. Saved models, row forecasts, source/model/sample hashes, exact metric totals and library versions are preserved. The artifact manifest records compressed archive hashes.

Every model is evaluated with continuous q=y_hat. M5 additionally emits nearest-integer stock quantities with a fixed rule; Favorita preserves fractional sales units. NSC is `(2 * shortage + excess) / observed sales`, an explicit project assumption rather than a universally mandated formula. The source brief does not specify its weights. The report includes full original-column availability tables and the source/range of each final predictor.

## What is implemented

PCA + Ridge, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost and LightGBM are compared with lag-14 seasonal naive, shifted moving average and per-series-mean baselines. The three systematic analyses are data/prediction visualization, computational efficiency and grouped error analysis. Every analysis covers all eight final models on both panels.

Earlier experiments include M5 chronological cleaning, feature selection, three-origin budget comparisons, forests, shared history, weighted ensembles, development-calibrated stock policies, a fixed-reference training/validation/test check, and the 40% Favorita transfer/model-suite checks. Each is identified separately in the experiment catalog. The superseded shared-development run is flagged for its embargo-history defect and is excluded from authoritative scores.

## Repository layout

| Location | Contents |
| --- | --- |
| `scripts/` | Source preparation, feature engineering, experiments, evaluation, report/dashboard generation and result verification |
| `tests/` | Leakage, temporal coverage, metrics, selection, artifact and interface logic checks |
| `reports/` | Final PDF/Markdown, figures, structured results and labeled historical experiment records |
| `dashboard/` | Static interactive interface and generated aggregate bundles |
| `models/` | Original reference artifacts and compressed final fitted models |
| `results/` | Final per-row forecast/quantity archive and archive checksums |

The supplied project problem statement remains at [Topic3_Retail_Stock_Planning.pdf](Topic3_Retail_Stock_Planning.pdf). The final report explains methodology, results, interpretations and limitations.
