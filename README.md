# High-4: Retail Stock Planning

High-4 is a forecasting and stock-planning project built on Walmart's M5 daily sales data. It predicts **observed unit sales for each product–store series 14 days ahead** and compares forecast-based stocking policies. The project focuses on leakage-safe validation, transparent cost assumptions, and reproducible comparisons with simple baselines.

> **Current status:** the unchanged Phase 7 LightGBM reference has now been evaluated on the holdout at the user's explicit request. WAPE is **59.94% training**, **64.64% validation**, and **60.06% test**. See the [fixed reference evaluation](reports/m5_reference_split_evaluation.md) for dates, provenance and limitations. The holdout is now known; later choices informed by it cannot claim an untouched test. The development moving-average baseline reached 74.60% WAPE.
>
> **Ensemble candidate:** a volume-tiered weighted ensemble reached **63.41% WAPE** on the same block and **62.93%** pooled out-of-fold WAPE across six earlier folds (reference: 64.00%), improving every fold. It is proposed for the one-time holdout evaluation; see [ensemble results](reports/m5_ensemble_results.md).

## Contents

- [Problem and scope](#problem-and-scope)
- [Data and evaluation design](#data-and-evaluation-design)
- [Forecasting approach](#forecasting-approach)
- [Current results](#current-results)
- [Dashboard](#dashboard)
- [Setup and baseline reproduction](#setup-and-baseline-reproduction)
- [Development experiments](#development-experiments)
- [Repository map](#repository-map)
- [Limitations](#limitations)
- [Project references](#project-references)
- [Project handoff and remaining work](reports/project-handoff.md)

## Problem and scope

The project asks how well daily sales can be forecast for individual product–store pairs and how those forecasts affect stocking decisions. The selected scope is the `FOODS_3` department at Walmart's four California stores. It contains **823 items**, **4 stores**, and **4,548,856 daily rows** from **January 1, 2012 through June 19, 2016**. The target, `units_sold`, is the recorded number of units sold on a product–store–date.

The target is observed sales, not uncensored customer demand. The source does not include inventory levels or stockout labels, so zero sales can mean no demand or unavailable stock. This limits what either forecast accuracy or simulated shortage can establish.

## Data and evaluation design

The data was selected from daily retail forecasting datasets because M5 provides SKU–store unit counts and several years of history. The project retains the California `FOODS_3` subset and preserves valid zeros, large observations, and each series' observed start date. It does not fill dates before a product–store series begins.

| Partition | Dates | Rows | Use |
| --- | --- | ---: | --- |
| Development | Jan 1, 2012–Jan 8, 2016 | 4,012,373 | Feature work, tuning, and development comparisons |
| Latest development validation | Nov 28, 2015–Jan 8, 2016 | 138,054 | Final development comparison; previously used during feature selection |
| Final holdout | Jan 9–Jun 19, 2016 | 536,483 total; 535,781 eligible | Reserved for one final evaluation after model and policy decisions are fixed |

The holdout contains five series that first appear during the holdout. Their **702 rows** have no valid development history and are excluded from eligible scoring. The split manifest records the eligibility decision.

### Forecast timing

For a prediction for date `t`, the model may use sales observations only through **`t − 14`**. Lags and rolling statistics are calculated by calendar date and end at that cutoff. Missing historical observations remain missing rather than being shifted by row position or replaced with a recorded zero.

Validation is a sequence of daily rolling 14-day decisions. It is not one forecast issued at the start of the entire 42-day validation block. Each fit uses labels available by the first forecast cutoff in its window; later validation feature rows can use newly observed sales once those dates fall before their own `t − 14` cutoff.

The main comparison windows are April 4–May 15, August 8–September 18, and October 3–November 13, 2015 for tuning experiments. The latest development comparison is November 28, 2015–January 8, 2016. All windows precede the final holdout.

## Forecasting approach

### Baselines

The project compares the global model with simple forecasts that are easy to interpret:

- **Seasonal naive:** sales on the same weekday two weeks earlier (`t − 14`).
- **Moving average:** mean observed sales over the 28 days ending at `t − 14`.
- **Series average:** mean sales for that product–store series over labels available at the fit cutoff.

### Reference model

The reference is one global **LightGBM regression model with L1 loss**, trained across eligible product–store observations. The frozen Phase 7 model uses 63 leaves, 220 boosting rounds, and a minimum of 200 training rows per leaf. Its 21 predictors cover:

- Recent demand lags at 14, 21, 28, 42, and 56 days.
- Rolling means at 7, 28, and 56 days, plus 28-day variability, nonzero-sales rate, and observed-day count.
- Calendar position: weekday, month, day of month, day of year, and ISO week.
- Annual history: sales 364 days earlier and a 15-day mean from the prior-year window.
- Date-derived New Year's Day, Thanksgiving, and Christmas indicators.

The feature list is frozen in [`reports/m5_final_feature_selection.json`](reports/m5_final_feature_selection.json). Identifiers remain available for grouping but are not model inputs in the frozen reference. Recorded prices, promotion schedules, and raw event flags are omitted because their availability 14 days before the forecast date is not established. California SNAP was tested but did not add value to the frozen model.

### Metrics and stocking policies

Forecast accuracy is reported as **WAPE**:

```text
WAPE = sum(abs(predicted units - observed units)) / sum(observed units)
```

This pools absolute error and sales across rows; it is not the mean of per-series percentage errors.

The project adopts linear newsvendor stocking cost with shortage cost 2, excess cost 1, and normalization by total observed units sold. These explicit project defaults preserve comparability with the existing experiments. See the [evaluation protocol](reports/evaluation_protocol.md).

```text
provisional NSC = (2 × short units + excess units) / observed units sold
```

The Phase 7 comparison includes stocking the point forecast, adding a tuned safety margin and rounding up, and rounding up a separate two-thirds quantile forecast. Operational quantities use whole units, while the required q = y_hat comparator remains continuous. Calibrate each policy on development using the same cost weights as evaluation.

## Current results

### Phase 7 reference on latest development validation

The latest block has 138,054 product–store–date rows and 267,839 observed units. The model fit used labels through November 14, 2015. The same block contributed to prior feature selection, so these values are for development comparison only.

| Forecast | WAPE | Provisional NSC using forecast as quantity |
| --- | ---: | ---: |
| Seasonal naive | 86.75% | 1.2943 |
| 28-day moving average | 74.60% | 1.0880 |
| Series average | 101.97% | 1.3667 |
| **Global LightGBM reference** | **64.64%** | **1.0724** |

On this block the reference forecast totals 55,061 units below observed sales. Its lower WAPE improves on the baselines, but that does not remove the sales-censoring limitation or establish the best stock policy.

| LightGBM stocking policy | Short units | Excess units | Provisional NSC |
| --- | ---: | ---: | ---: |
| Stock the forecast | 114,101 | 59,040 | **1.0724** |
| Add 0.25 units and round up | 76,649 | 145,403 | 1.1152 |
| Round up the two-thirds quantile | 57,797 | 187,953 | 1.1333 |

The safety and quantile policies reduce short units on this validation block but increase excess enough to raise cost under the provisional weights. Policy calibration used the two older tuning windows.

### Model-improvement experiments

Experiments are bounded to development data and leave the Phase 7 reference unchanged unless their selection rule is satisfied. None of the committed challenger results below replaces the reference.

| Experiment | Development finding | Decision |
| --- | --- | --- |
| Cross-store and holiday-aligned features | Best challenger pooled WAPE was 61.99% versus 62.23% for the reference across three earlier folds. Its 0.245 percentage-point gain fell just short of the required 0.25-point minimum. On the latest block it scored 64.73% WAPE and 1.0741 NSC, both slightly worse than the reference. | Keep the reference. See [`reports/m5_shared_history_tuning.json`](reports/m5_shared_history_tuning.json). |
| Forest and seasonal-feature candidates | The reference was selected at 62.23% pooled WAPE. The best pooled challenger scored 62.32%; on the latest block the seasonal L1 candidate scored 65.01% versus 64.64% for the reference. | Keep the reference. See [`reports/m5_forest_tuning.json`](reports/m5_forest_tuning.json). |
| Weighted ensembles (three rounds) | Out-of-fold, WAPE-optimal blend weights over LightGBM, XGBoost, forest and baseline members. Round 3 combines Phase 7-feature and extended-feature L1 models with volume-tiered weights. It scored 62.93% pooled WAPE across six earlier folds, including the 2014 holiday season, against 64.00% for the reference, and 63.41% on the latest block against 64.64%. Round 2's extended-feature blend won three non-holiday folds but lost on the holiday-season latest block (65.04%). | Round 3 passes the gate and is the proposed holdout candidate. See [`reports/m5_ensemble_results.md`](reports/m5_ensemble_results.md). |
| Per-store LightGBM specialist | A six-fold holiday-aware specialist blend reached 63.59% pooled WAPE versus 64.00% for the pooled reference, improving each fold. On the latest block it scored 64.76% versus 64.64% for the reference, so it was not promoted; Round 3 remains better at 63.41%. | [Specialist experiment](reports/m5_store_specialist_experiment.md) |
| Expanded seasonal-history experiment | Adds same-weekday summaries, robust/longer rolling summaries, product/store categories, recency weighting, and a Poisson challenger. It has a fixed earlier-fold selection protocol and a separate development-only comparison. | Experimental code only; see the [handoff](reports/m5_improvement_handoff.md). It does not automatically promote a model. |

The latest development block has already informed earlier work. Repeated selection on development windows can overfit; final model decisions should be made before evaluating the reserved holdout.

## Course rubric benchmark

The project brief permits one to three datasets from AutoGluon FEV and requires the daily (`1D`) configuration. This project uses two: recommended `m5_1D` (California `FOODS_3`, four stores) and `favorita_stores_1D`. M5 retains the 823-product item/store stock-planning scope; Favorita provides a separate retail panel to check how the same approach transfers. The official FEV catalog lists both as daily configurations. The M5 feature-engineered scope has 4,548,856 dated rows; the Favorita development panel has 1,579 series. No target labels from either reserved holdout were materialized or scored.

The rubric comparison implements PCA + Ridge, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, and LightGBM with L1 loss. Every estimator on both datasets uses the same 17 lag, rolling-demand, and calendar features, a fixed-seed 250,000-row training cap, the 14-day forecast lead, a 42-day validation window, and a reserved final 10% holdout. PCA is paired with Ridge because PCA alone is dimensionality reduction, not a predictor. The sample cap makes scikit-learn comparisons feasible; this suite is separate from the full-data M5 Phase 7 reference and Round 3 ensemble.

Three rubric analyses are selected and run across all eight models on both datasets:

- **Feature analysis:** remove the calendar, holiday, and SNAP feature group and compare WAPE.
- **Efficiency:** record fit time, inference time, and serialized model size.
- **Error analysis:** break validation errors down by store, training sales-volume tier, training zero-sales frequency, and date.

The shared-protocol results and method are in [`reports/fev_multi_dataset_benchmark.md`](reports/fev_multi_dataset_benchmark.md). The separate M5-specific benchmark is in [`reports/m5_rubric_benchmark.md`](reports/m5_rubric_benchmark.md). The dashboard's Models view lets users switch datasets and inspect model scores and analyses. Reproduce them with:

```sh
python scripts/fetch_fev_favorita_1d.py
python scripts/prepare_fev_daily_development.py --output-dir data/fev_daily_development_run
python scripts/build_fev_daily_features.py --data-dir data/fev_daily_development_run
python scripts/benchmark_fev_daily.py --data-dir data/fev_daily_development_run --output-dir models/m5_accuracy_improvement/rubric_multi_dataset_run
python scripts/export_m5_rubric_dashboard.py --input-report models/m5_accuracy_improvement/rubric_multi_dataset_run/report.json
```

All partitions are development-only; the benchmark does not materialize or score either reserved holdout. The existing M5-specific full-data LightGBM reference and Round 3 candidate remain better on the M5 block than the intentionally shared cross-dataset feature pipeline.

## Dashboard

The static dashboard displays committed **development validation** results. It includes:

- An overview of sales, forecasts, and error trends.
- Store and date filters, with filters carried across views and preserved in the page URL.
- Daily error analysis with sorting and chart inspection.
- A stock-policy view with a cost simulator for changing shortage and excess weights.
- A Models view with WAPE, bias, and provisional NSC on the latest block, plus WAPE across six earlier folds. These aggregate ensemble results cover all four stores.
- A course benchmark panel with an M5/Favorita selector, model-family comparisons, calendar ablation, efficiency, and validation errors by store, volume, sparsity, and date.
- CSV exports for the selected view. The reference views use the active filters and the stock-policy export includes the active cost scenario.

Run a local static server from the repository root:

```sh
python -m http.server 8000
```

Then open <http://localhost:8000/dashboard/>. The dashboard does not use the final holdout.

After reproducing Phase 7 predictions, refresh the bundled dashboard data with:

```sh
python scripts/export_m5_dashboard.py --model-dir models/m5_phase7_reproduced
```

Refresh the aggregate Models view from the committed reports with:

```sh
python3.12 scripts/export_m5_model_comparison.py
```

See the [project handoff](reports/project-handoff.md) for completed work, source reports, and open team decisions.

## Setup and baseline reproduction

### Requirements

- Python 3.12
- Packages pinned in [`requirements.txt`](requirements.txt)
- Network access for the first data preparation, which downloads a pinned AutoGluon M5 release
- On macOS, LightGBM may require the OpenMP runtime `libomp`

Create and activate a virtual environment, then install dependencies:

```sh
python3.12 -m venv .venv                 # macOS/Linux
# Windows PowerShell: py -3.12 -m venv .venv
source .venv/bin/activate                 # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

From the repository root, reproduce the cleaned data, chronological splits, audited features, and Phase 7 reference model:

```sh
python scripts/prepare_m5_subset.py
python scripts/clean_m5.py
python scripts/split_m5_data.py
python scripts/audit_m5_data.py --cleaning-only
python scripts/build_m5_features.py
python -m unittest discover -s tests -v
python scripts/train_m5_models.py --output-dir models/m5_phase7_reproduced
```

The preparation script verifies the source checksum and creates the California `FOODS_3` subset under `data/`. Data partitions, engineered Parquet features, and row-level predictions are generated locally and are not committed. The training script reads the development partitions and the frozen feature list; the command above writes a new model directory so it does not overwrite the checked-in Phase 7 artifacts.

The pipeline stages are:

1. `prepare_m5_subset.py` downloads and validates the pinned source, then extracts the project subset.
2. `clean_m5.py` applies the documented key, target, date, and scope checks.
3. `split_m5_data.py` creates development and final-holdout partitions plus an eligibility manifest.
4. `audit_m5_data.py` checks the development data; `build_m5_features.py` creates cutoff-safe features.
5. `train_m5_models.py` tunes on earlier development windows and reports the latest development comparison.

The downloaded upstream file contains the complete source arrays. The separate development-only preparer described below slices development dates before expanding daily target arrays, but downloading and decoding the source still transports holdout bytes. For physical separation from holdout data, use development partitions supplied by a data custodian.

## Development experiments

Experiment outputs are written to local report/model paths. Use new output paths for reruns; scripts refuse to overwrite existing reports or output directories.

### Expanded seasonal-history experiment

On a fresh clone, prepare development-only partitions, run the protocol tests, then run the experiment:

```sh
python scripts/prepare_m5_development.py
python -m unittest discover -s tests -v
python scripts/experiment_m5.py --output-dir models/m5_experiment
```

The preparer writes to `data/m5_experiment_splits/` and does not create a holdout partition. If the Phase 7 splits already exist, skip preparation and pass `--split-dir data/splits` to `experiment_m5.py`. The experiment rejects holdout dates in its inputs, saves its model selection before scoring the latest development block, and records input hashes, versions, cutoffs, predictions, and policy metrics. See the [experiment handoff](reports/m5_improvement_handoff.md) for its protocol and limitations.

### Cross-store and holiday-aligned features

This experiment requires the Phase 7 development splits, engineered features, and validation report. It evaluates peer-store history and annual/holiday-aligned signals on three earlier folds, freezes the selection, and then scores the latest development block.

```sh
python scripts/tune_m5_shared_history.py --report models/m5_shared_history_reproduced.json
```

The command writes the report and a sibling `models/m5_shared_history_reproduced_selection.json`. The checked-in reference report and fold-level selection are [`reports/m5_shared_history_tuning.json`](reports/m5_shared_history_tuning.json) and [`reports/m5_shared_history_tuning_selection.json`](reports/m5_shared_history_tuning_selection.json).

### Forest and seasonal-feature comparison

This experiment uses the same Phase 7 features and validation protocol. Forest fits are capped at a deterministic 250,000-row training sample; validation scores use every eligible row. The scikit-learn version used by the committed report is pinned in `requirements.txt`. Run:

```sh
python scripts/tune_m5_forests.py --report models/m5_forest_reproduced.json
```

The script writes the report and its sibling selection file. Checked-in results are in [`reports/m5_forest_tuning.json`](reports/m5_forest_tuning.json) and [`reports/m5_forest_tuning_selection.json`](reports/m5_forest_tuning_selection.json).

### Weighted ensembles

These require the Phase 7 splits and engineered features. Each run writes `selection.json` before it reads the latest block, and refuses to overwrite an existing output directory. From `scripts/`:

```sh
python ensemble_m5.py --output-dir ../models/m5_ensemble                     # round 1, ~40 min
python ensemble_m5_extended.py --profile combined --seasonal-folds \
    --output-dir ../models/m5_ensemble_combined                             # round 3 candidate, ~80 min
```

`ensemble_m5_extended.py` builds a leakage-tested extended feature cache from the training split in `data/features_extended/` on first use. Options: `--seasonal-lift` adds last-year seasonal-lift features, `--holiday-fallback` adds a blend that uses the reference near major holidays, and `--lagged-price` adds completed-week prices. Prices are excluded under the current project rule. The protocol, results and limitations are in [`reports/m5_ensemble_results.md`](reports/m5_ensemble_results.md).

## Algorithm benchmarks

The fixed-budget comparison covers Ridge, PCA + Ridge, Decision Tree, Random
Forest, AdaBoost, gradient boosting, LightGBM and XGBoost. Each model uses the
same 50,000 training observations per origin and all eligible validation rows.
The comparison includes prediction visualization, efficiency measurements and
error analysis.

Read the [benchmark results](reports/m5_benchmark_results.md) and
[evaluation protocol](reports/evaluation_protocol.md).

~~~sh
python scripts/prepare_m5_development.py
python scripts/benchmark_m5_algorithms.py --output-dir models/m5_algorithm_reproduced
python scripts/export_m5_benchmarks.py --report models/m5_algorithm_reproduced/benchmark_report.json
python -m unittest discover -s tests -v
node tests/dashboard_benchmarks.test.cjs
~~~

Skip preparation when the development files already exist. Existing Phase 7
splits can be supplied with --split-dir data/splits. Serve the repository and
open /dashboard/benchmarks.html to compare models, windows and error groups,
rank accuracy or efficiency, and export CSV. The fixed training budget and
numeric calendar representation are documented beside the results.

## Accuracy and stocking-cost audit

The [forecast accuracy review](reports/forecast_accuracy_review.md) independently
reproduces reference WAPE, checks lag/window alignment, compares scoring grains
and calibrates integer stocking rules on earlier development windows. The
required row-level WAPE is 64.64%, corresponding to MAE 1.254 units against mean
sales of 1.940 units. The same reference forecasts have 21.64% WAPE on all-store
daily totals. The primary metric remains product-store-day WAPE.

Calibrating quantile rounding on earlier windows gives latest development NSC
1.01246, compared with 1.13332 for upward rounding. This is development evidence,
and the final holdout remains reserved. The trainer now compares multiple integer
policies and keeps the continuous q=y_hat comparator.

## Repository map

| Path | Purpose |
| --- | --- |
| `dashboard/` | Static development-validation dashboard and bundled aggregate data |
| `scripts/prepare_m5_subset.py`, `clean_m5.py`, `split_m5_data.py` | Source preparation, cleaning, and chronological partitioning |
| `scripts/audit_m5_data.py`, `build_m5_features.py` | Development data checks and leakage-safe feature construction |
| `scripts/select_m5_features.py`, `freeze_m5_features.py` | Feature comparison and frozen Phase 7 predictor selection |
| `scripts/train_m5_models.py` | Reference LightGBM training, baseline comparison, and stocking-policy calibration |
| `scripts/benchmark_m5_rubric.py` | PCA, tree, boosting, efficiency, ablation, and error benchmark on development data |
| `scripts/train_m5_rubric_winner.py` | Persist the selected course-benchmark model and verify its validation score |
| `scripts/benchmark_fev_daily.py` | Shared-protocol course benchmark across M5 and Favorita `1D` |
| `scripts/prepare_fev_daily_development.py` | Development-only chronological panels for M5 and Favorita |
| `scripts/build_fev_daily_features.py` | Shared 14-day-safe lag, rolling, and calendar features |
| `scripts/experiment_m5.py`, `tune_m5_shared_history.py`, `tune_m5_forests.py` | Development-only model experiments |
| `scripts/ensemble_m5.py`, `ensemble_m5_extended.py`, `rescore_m5_blend.py` | Weighted ensemble experiments and out-of-sample rescoring of a frozen blend |
| `scripts/m5_ensemble_weights.py`, `m5_extended_features.py` | WAPE-optimal blend weights and selection gate; extended 14-day-safe predictors |
| `tests/` | Synthetic tests for feature timing, data handling, and selection rules |
| `reports/` | Data audits, frozen selections, validation reports, experiment results, and handoff notes |
| `BRAIN.md` | Detailed chronological project decision log |

## Limitations

- **Observed sales are censored demand.** Inventory and stockout indicators are absent, so lost sales cannot be identified or corrected.
- **Costs are project assumptions.** Default NSC uses shortage cost 2, excess cost 1 and observed-sales normalization. The dashboard supports sensitivity analysis under alternative costs.
- **The latest validation is not an untouched test.** It was used during feature selection and should be interpreted as a development comparison.
- **The final holdout is reserved.** Do not use it to choose features, tune hyperparameters, or select a stock policy. Evaluate it once after development decisions are frozen.
- **Scope is limited.** Results describe California `FOODS_3` products in this M5 subset; they do not establish performance for all Walmart products or other regions.
- **Feature availability matters.** Recorded prices and some event/promotion schedules lack verified 14-day advance availability and are therefore excluded from the reference model.

## Project references

- [Project brief](Topic3_Retail_Stock_Planning.pdf)
- [Dataset selection and data audit](reports/m5_data_audit.md)
- [Cleaning and project decisions](BRAIN.md)
- [Frozen Phase 7 features](reports/m5_final_feature_selection.json)
- [Phase 7 validation report](models/m5_phase7/validation_report.json)
- [Validation errors and stocking trade-offs](reports/m5_validation_diagnostics.md)
- [Cross-store experiment results](reports/m5_shared_history_tuning.json)
- [Forest experiment results](reports/m5_forest_tuning.json)
- [Weighted ensemble results](reports/m5_ensemble_results.md)
