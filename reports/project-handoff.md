# High-4 project handoff

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


## Project status

High-4 forecasts daily unit sales for Walmart M5 `FOODS_3` items at four California stores. Each forecast for day `t` uses observed sales through the end of day `t − 14`. It produces a point forecast `y_hat` and compares stocking quantities `q`. The repository uses Phase 7 LightGBM as its reference. Round 3 is the proposed forecast candidate. The final holdout is reserved and has no reported score.

## Work completed

| Stage | What the team did and why | Evidence |
| --- | --- | --- |
| Dataset selection | Selected a daily, multi-series retail dataset with a unit-sales target and several years of history. The subset has 4,548,856 rows, 823 items, and four stores. | [Dataset shortlist](Retail%20stock%20planning%20datasets.md) |
| Audit and cleaning | Retained the original input alongside a cleaned output. Preserved valid zeros, demand spikes, and observed series start dates. Flagged price and event fields whose advance availability was unverified. Observed sales can be censored by stockouts. | [Data audit](m5_data_audit.md) · [Cleaning decisions](experiments.md#cleaning-decisions) |
| Chronological split | Kept 4,012,373 development rows through Jan 8, 2016. The latest validation block is Nov 28, 2015 through Jan 8, 2016, with 138,054 rows. Reserved Jan 9 through Jun 19, 2016 as the final 10% of days. Five series start during the holdout, leaving 535,781 eligible rows. | [Split and eligibility](experiments.md#chronological-split) |
| Features and leakage controls | Built date-aligned lags and rolling windows, calendar and annual signals, and checks that later sales cannot affect historical features. Froze 21 Phase 7 predictors after validation comparisons. | [Feature log](experiments.md#phase-5-feature-engineering) · [Frozen features](m5_final_feature_selection.json) |
| Baselines, reference, and stock policies | Compared seasonal naive, moving average and series average with global L1 LightGBM. Evaluated forecast quantity, a rounded safety margin and a separate rounded quantile forecast. | [Phase 7 report](../models/m5_phase7/validation_report.json) · [Error analysis](m5_validation_diagnostics.md) |
| Development experiments | The forest and cross-store challengers did not replace the reference. The weighted ensemble trials added holiday coverage after extended features performed poorly on the latest block. Round 3 passed the six-fold forecast selection gate. | [Forest scores](m5_forest_tuning.json) · [Cross-store scores](m5_shared_history_tuning.json) · [Ensemble results](m5_ensemble_results.md) |
| Dashboard | Added store/date filters, daily error charts, a shortage/excess cost simulator, and aggregate model comparisons with CSV exports. | [Dashboard instructions](../README.md#dashboard) |
| Course comparison benchmark | Implemented PCA + Ridge, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, and LightGBM L1. Added feature ablation, model efficiency, and error breakdowns; saved a repeatable LightGBM benchmark artifact and dashboard view. | [Benchmark report](m5_model_comparison.md) · [`benchmark_retail_models.py`](../scripts/benchmark_retail_models.py) |
| Second daily dataset | Added Favorita Stores `1D` from the same FEV source and ran all eight models and three analyses with the same 17 predictors, cutoff, sampling and metrics as M5. Both final holdouts remain untouched. | [Two-dataset benchmark](fev_multi_dataset_benchmark.md) · [Dataset selection](Retail%20stock%20planning%20datasets.md) |
| Per-store specialist | Tested a per-store challenger over six M5 seasonal folds. Its blend improved pooled out-of-fold WAPE but was slightly worse than the reference on the latest development block, so it does not replace Round 3. | [Specialist report](m5_store_specialist_experiment.md) |

## What the validation results support

| Model | Pooled WAPE on six earlier folds | Latest-block WAPE | Latest-block provisional NSC with `q = y_hat` |
| --- | ---: | ---: | ---: |
| Phase 7 LightGBM reference | 64.00% | 64.64% | 1.0724 |
| Round 1 ensemble | 63.25% | 63.73% | 1.0667 |
| Round 2 ensemble | — | 65.04% | 1.0827 |
| Round 3 ensemble | 62.93% | 63.41% | 1.0729 |

Round 3 improved WAPE on each of the six earlier folds. The latest block informed earlier feature work and the choice to expand the seasonal folds. The reported results are development estimates. The round 1 scores on the three added folds use frozen weights from its original folds. See the [experiment protocol](m5_ensemble_results.md#protocol) and [limitations](m5_ensemble_results.md#limitations).

Round 1 had the lowest latest-block NSC of the four models at the provisional 2:1 shortage-to-excess cost ratio. Round 3 underforecast total sales by 24.3%, compared with 20.6% for the reference. Model selection by WAPE and stocking policy selection by NSC require separate decisions.

## Run and refresh the dashboard

Serve the repository from its root with `python3.12 -m http.server 8000`, then open <http://localhost:8000/dashboard/>. The Overview, Error analysis and Stock policies views use the bundled daily store aggregates for Phase 7. The Models view uses all-store aggregates from the committed ensemble reports. Its latest-block and earlier-fold CSVs contain separate score tables. WAPE and bias are ratios in the exported files.

To refresh the Models view after updating the source reports, run `python3.12 scripts/export_m5_model_comparison.py`. The exporter reads only the four committed ensemble reports and rejects reports marked as reading the holdout or containing dates after development. To refresh the reference views from reproduced validation predictions, follow the separate [dashboard export command](../README.md#dashboard).

## Remaining team work

1. Apply the documented project NSC convention with default shortage/excess costs 2 and 1 and observed-sales normalization. Keep q=y_hat as a continuous comparator and evaluate operational quantities as whole units.
2. Inspect and freeze the forecast candidate, comparison baselines, and stocking policy using development evidence. Calibrate the ensemble's stocking policy on development windows if it is chosen.
3. Record the frozen evaluation plan before anyone opens the final holdout. Run the one-time evaluation only after the team authorizes it, and report WAPE and NSC for eligible rows with the date range and exclusions.
4. Update the project report with the final results and distinguish them from the numbers on the current validation dashboard.
