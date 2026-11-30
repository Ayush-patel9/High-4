# M5-only benchmark using the frozen Phase 7 feature list

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


This is a supplementary M5-only benchmark using the frozen 21-feature M5 list. For the course’s final cross-dataset model comparison, use the shared 17-feature M5/Favorita results in [`fev_multi_dataset_benchmark.md`](fev_multi_dataset_benchmark.md). The shared pipeline is required to compare more than one dataset consistently; the M5-only run remains useful for examining its richer predictors.

## Method

The benchmark uses the project’s Walmart M5 `FOODS_3` scope: 823 products across four California stores. It uses the frozen, audited features and a 14-day forecast cutoff. All models receive the same deterministic 250,000-row sample drawn from the 3,831,588 available training rows through November 14, 2015. Validation uses the same 138,054 rows from November 28, 2015 through January 8, 2016. The reserved holdout was not read or scored.

Missing history features use the same explicit `-1` sentinel for every estimator. Predictions are clipped at zero. Accuracy is WAPE; bias and provisional NSC are also recorded. NSC uses shortage cost 2 and excess cost 1 because the problem brief does not specify cost weights. This model suite is a course benchmark, distinct from the full-data Phase 7 and Round 3 accuracy results.

PCA is paired with Ridge regression because PCA transforms predictors but does not predict a target by itself. The tree/boosting comparison includes Decision Tree, Random Forest, AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, and LightGBM L1.

## Model comparison

| Model | Validation WAPE | Fit seconds | Inference seconds | Model bytes |
| --- | ---: | ---: | ---: | ---: |
| LightGBM L1 | 65.72% | 3.7 | 0.43 | 670,219 |
| Histogram Gradient Boosting | 65.85% | 4.6 | 0.56 | 450,202 |
| XGBoost | 67.92% | 5.9 | 0.17 | 825,992 |
| Gradient Boosting | 72.87% | 35.9 | 0.11 | 86,680 |
| Random Forest | 74.25% | 19.7 | 0.19 | 10,280,748 |
| PCA + Ridge | 75.06% | 0.4 | 0.03 | 3,518 |
| Decision Tree | 76.47% | 3.5 | 0.02 | 165,666 |
| AdaBoost | 82.93% | 60.0 | 0.46 | 71,341 |

LightGBM leads this shared-sample comparison, with Histogram Gradient Boosting within 0.13 percentage points. The established full-data Phase 7 reference scored 64.64% on the same validation window, and the development-selected Round 3 ensemble scored 63.41%. The sample-trained comparison winner therefore does not replace the existing accuracy candidate. The comparison is for model-family coverage, not a claimed accuracy improvement.

## Selected analysis A: feature ablation

The calendar group (weekday, month, day-of-month, day-of-year, week number, holiday flags, and SNAP) was removed and each model was refit on the same sample.

| Model | All features | Without calendar | WAPE change |
| --- | ---: | ---: | ---: |
| LightGBM L1 | 65.72% | 66.37% | +0.65 pp |
| Histogram Gradient Boosting | 65.85% | 66.49% | +0.64 pp |
| XGBoost | 67.92% | 68.88% | +0.96 pp |
| Gradient Boosting | 72.87% | 72.87% | +0.01 pp |
| Random Forest | 74.25% | 74.80% | +0.55 pp |
| PCA + Ridge | 75.06% | 76.78% | +1.73 pp |
| Decision Tree | 76.47% | 76.10% | −0.37 pp |
| AdaBoost | 82.93% | 82.77% | −0.16 pp |

Calendar features help the stronger pooled boosting models; the small improvements for Decision Tree and AdaBoost do not generalize across the suite.

## Selected analysis E: error analysis

LightGBM’s common-sample WAPE is **79.72%** for CA_4, versus 62.12%–66.08% for the other stores. Grouping series by mean training sales gives **97.97%** WAPE for the lowest-volume third, **82.66%** for the middle third, and **57.91%** for the highest-volume third. Grouping by training zero-sales rate gives **96.85%** WAPE for series with at least 75% zero days, versus **54.74%** for series below 25% zero days. By month, WAPE is **66.45%** in December, compared with **60.87%** for November and **64.82%** for January.

The weak score is concentrated in low-volume and intermittent series, particularly at CA_4. On December 25, observed sales total just 6 units; WAPE for that date exceeds 44,000% because its denominator is tiny, while its 2,680 absolute-error units are about 1.5% of the validation block's total absolute error. This shows how a single closure/holiday can create an extreme per-date WAPE without dominating pooled WAPE. It is evidence that the task is difficult at the selected product/store granularity; it is not evidence that the recommended M5 dataset is invalid. Observed sales may also understate demand during stockouts because inventory labels are absent.

## Selected analysis C: efficiency

Histogram Gradient Boosting and LightGBM combined low fit time (4.6 and 3.7 seconds) with the best WAPE scores. AdaBoost was the slowest at 60 seconds and least accurate. Random Forest produced the largest serialized model (about 10.3 MB) and took 19.7 seconds to fit. Inference is under one second for every model on this validation block. These timings are machine-specific and were measured on the same sampled matrix.

## Dataset decision

The brief permits one to three daily FEV datasets. A single M5 dataset is valid and this project meets the brief’s scope and daily-frequency constraints. Favorita `1D`, used by another team, is a valid optional second dataset. It provides 1,579 series and daily sales, promotion, oil-price, and holiday sequences, but target-date realized covariates would need to be excluded or lagged under the 14-day cutoff. Adding it would be useful as a cross-dataset robustness comparison; it is not necessary for compliance and cannot be assumed to improve accuracy. The official FEV catalog lists both `m5_1D` and `favorita_stores_1D` as daily datasets.

## Reproduction

```sh
python scripts/benchmark_retail_models.py
python scripts/save_m5_comparison_model.py
python scripts/reanalyze_m5_comparison_errors.py
python scripts/export_development_comparison.py
```

The machine-readable development report, validation predictions, model card, and saved LightGBM sample model are stored under the ignored `models/m5_accuracy_improvement/comparison_benchmark_v3/` directory. The dashboard bundle is generated from that report; it contains only development validation results used for display.
