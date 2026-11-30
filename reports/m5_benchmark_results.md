# Algorithm benchmarks and error analysis

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


These experiments compare eight regression pipelines on common development windows. Results are from actual runs. The final holdout is reserved.

## Questions and method

We compared a standalone tree, a forest and four prescribed boosting types under one bounded training budget. The linear pair asks whether reducing correlated predictors improves forecasting. Every pipeline received the same deterministic sample of 50,000 eligible training rows at each origin and the same 21 raw predictors. All valid observations for series with history by the first forecast cutoff were scored. Recorded zero sales were retained.

| Validation dates | Fit labels through | Training sample | Evaluated rows | Rows without history at origin |
| --- | --- | ---: | ---: | ---: |
| April 4 to May 15, 2015 | March 21, 2015 | 50,000 | 136,458 | 419 |
| August 8 to September 18, 2015 | July 25, 2015 | 50,000 | 137,466 | 397 |
| November 28, 2015 to January 8, 2016 | November 14, 2015 | 50,000 | 138,054 | 0 |

There are 411,978 scored rows and 894,005 observed units across the three windows. The 816 excluded earlier-fold rows have no history at their own origin. This development eligibility rule is separate from the final brief's development-history eligibility rule.

The models are fixed configurations, with no hyperparameter search on these results. The raw features follow the existing calendar-date SQL windows ending at t-14. Median imputation is learned on the sampled training rows. Ridge and PCA additionally use training-only scaling. PCA retains 95% of training variance and Ridge has alpha 10 in both pipelines. The tree benchmarks use numeric calendar values. This differs from the full-data reference's categorical weekday/month.

The Python environment uses the pinned requirements. Exact versions, model settings, training-sample hashes, data hashes, PCA variance ratios and individual measurements are in [the machine-readable report](m5_algorithm_benchmark.json). Local output at models/m5_algorithm_benchmark contains all fitted pipelines and row-level prediction Parquets. Summary metrics were reconciled from those preserved predictions using float64 reductions to avoid float32 summation discrepancies.

## Accuracy and efficiency

Pooled WAPE sums absolute errors across the three windows and divides by their total sales. NSC uses the project defaults of 2 per shortage unit and 1 per excess unit. The main accuracy/efficiency table uses the continuous q=y_hat comparator. The dashboard also reports NSC for ceil(max(y_hat, 0)) operational quantities. Fit time is summed over three fits. Prediction time sums each block's median of three repeated predictions. Pipeline size is the largest serialized model among the three fits.

| Pipeline | Pooled WAPE | Latest WAPE | Pooled NSC | Total fit seconds | Total predict seconds | Largest pipeline KB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 70.196% | 72.462% | 1.0422 | 0.75 | 0.553 | 2.2 |
| PCA + Ridge | 70.599% | 73.532% | 1.0409 | 1.07 | 0.550 | 4.0 |
| Decision Tree | 73.696% | 78.814% | 1.0880 | 2.86 | 0.743 | 69.4 |
| Random Forest | 70.202% | 74.706% | 1.0347 | 46.75 | 3.386 | 4854.5 |
| AdaBoost | 75.990% | 81.510% | 1.0971 | 53.53 | 3.441 | 128.9 |
| Gradient boosting | 66.840% | 68.452% | 1.1295 | 64.11 | 1.613 | 135.0 |
| LightGBM | 63.864% | 66.143% | 1.0638 | 5.17 | 4.168 | 295.0 |
| XGBoost | 67.113% | 69.185% | 1.0963 | 9.17 | 2.281 | 376.1 |

LightGBM has the lowest WAPE in all three windows and pooled WAPE of 63.864%. Gradient boosting is next at 66.840%, followed by XGBoost at 67.113%. This supports retaining gradient-boosted trees as a strong approach for these engineered histories under the chosen settings. It does not establish that one library wins under every training budget or tuning procedure.

The forest improves pooled WAPE over the single tree from 73.696% to 70.202%. Its averaging is consistent with reduced single-tree variance, although these models also differ in depth and feature subsampling. Ridge and the forest are almost tied in pooled WAPE under these settings. AdaBoost has the highest pooled error at 75.990%. Its difficult-case weighting and squared-error weak trees may respond poorly to intermittent, spiky outcomes. That remains a hypothesis supported by the error pattern below. A separate ablation would be needed to establish the mechanism.

The whole-unit forecast policy has pooled NSC 1.0733 for sampled LightGBM, 1.0609 for Ridge and 1.0903 for AdaBoost under the adopted costs. These are recalculated from the same saved forecasts using ceiling quantities. Their ranking differs from WAPE, reinforcing the need to select operational stock policies using cost.

## Prediction visualization and PCA

The Benchmarks dashboard shows observed and predicted daily totals for every pipeline and window. The daily table retains the sum of individual-row absolute errors, which need not equal the absolute difference of daily totals. Inspect the November period for holiday-related changes, and contrast it with April and August. The dashboard's daily curves summarize time patterns, while cohort tables show where aggregate curves hide differences.

PCA retains 12 of 21 components in April and 13 in August and November. Retained training variance is 95.16%, 96.18% and 96.23%. PCA + Ridge has pooled WAPE of 70.599%, compared with 70.196% for matched Ridge, a deterioration of about 0.403 percentage points. On the latest block it worsens WAPE by about 1.070 points.

The experiment therefore supplies no evidence that this 95%-variance PCA improves the matched linear forecast. High predictor variance and target relevance are different quantities. PCA mixes features into linear components, which can discard low-variance but useful signals and reduce direct interpretability. We tested one retention threshold, so this conclusion is specific to the fixed pipeline. PCA is not being promoted into the team's final candidate.

## Efficiency interpretation

LightGBM's three fits total about 5.17 seconds in this run, compared with about 46.75 seconds for the forest, 53.53 for AdaBoost, and 64.11 for gradient boosting. It combines the lowest measured WAPE with a relatively small fitted pipeline. Its total measured inference time, 4.168 seconds, is higher than the forest's 3.386 and the gradient booster's 1.613 in this measurement. Fitting and prediction costs have different rankings.

The forest is about 4.74 MB at its largest, compared with roughly 0.29 MB for LightGBM. Ridge is extremely compact and quick, but its forecast error is higher than LightGBM's. PCA increases preprocessing work and pipeline size while slightly worsening accuracy in this comparison.

Timings include preprocessing and prediction clipping. There is one measured fit per model/window, so fitting-time variability is unknown. Inference timings use three repetitions. Operating-system load, caches, threading and implementation overhead affect measurements. The numbers describe this machine and these fixed pipelines. A larger training sample could change both accuracy and rankings.

## Errors across models

The following table uses the latest development block and groups series using history through November 14. The slow-sales band has mean sales below one unit per observed day. The fast-sales band has at least five. The sparse band has at least 75% recorded zero-sales days.

| Pipeline | Slow-sales WAPE | Fast-sales WAPE | Sparse-series WAPE | Net prediction minus sales, units |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 116.95% | 57.40% | 138.69% | -989 |
| PCA + Ridge | 119.39% | 58.47% | 142.98% | 10,764 |
| Decision Tree | 123.96% | 64.13% | 151.07% | 18,906 |
| Random Forest | 120.62% | 59.11% | 143.71% | 19,903 |
| AdaBoost | 154.38% | 60.66% | 228.32% | 41,617 |
| Gradient boosting | 100.02% | 56.00% | 101.96% | -55,200 |
| LightGBM | 96.26% | 53.74% | 98.35% | -53,068 |
| XGBoost | 109.83% | 54.62% | 125.80% | -41,578 |

For sampled LightGBM, CA_4 has the highest store WAPE at 80.15%, while CA_3 accounts for the largest share of absolute error at 34.37%. CA_3's WAPE is lower, at 62.81%, because its sales denominator is larger. An error-reduction intervention should consider both relative difficulty and contribution to the total.

LightGBM's slow-sales band has 96.26% WAPE but contributes 17.69% of its absolute error. The middle-volume band contributes 45.24%, and the fast band 37.07%. The sparsest series have 98.35% WAPE but contribute only 3.30% of its error. High group WAPE does not automatically identify the largest source of pooled WAPE.

AdaBoost's sparse-series WAPE is 228.32%, compared with 98.35% for LightGBM. It overpredicts about 8,128 units within that sparse group on the latest block, whereas LightGBM underpredicts about 3,766. A weak learner or weighting scheme that raises predictions for rare outcomes can generate excess quantities on many zero days. The table is evidence of that pattern; further ablations would be needed to isolate the mechanism.

The L1 boosting pipelines tend to underpredict total sales. Ridge, the forest and AdaBoost have positive pooled bias in this run. Objectives that favor means and medians behave differently on skewed sales distributions. Negative net bias also appears in the team's reference/ensemble reports. Operational quantities should therefore be calibrated for the adopted shortage/excess costs independently of forecast WAPE.

## Scope, integration and remaining work

The UI is generated from the report using scripts/export_m5_benchmarks.py. It offers model/window/cohort selection, accuracy/efficiency ranking, keyboard chart inspection, daily tables and comparison CSVs. The automated dashboard logic test verifies all 96 window/model/cohort combinations plus ranking, keyboard selection and CSV export. Real-browser visual and responsive verification remains a manual verification item.

These training samples are much smaller than the full-data reference and ensemble fits. Their LightGBM differs in rounds and categorical treatment. Its latest 66.143% WAPE should be read in that context alongside the full-data reference's 64.64% and ensemble round 3's 63.41%. The new suite supplies common-budget model comparisons and does not select a new final model.

The latest development block previously informed team feature work and the seasonal-fold expansion. These scores are not independent final-test results. The project adopts shortage cost 2, excess cost 1, observed-sales normalization and whole-unit operational quantities, with a separate continuous comparator. The final model/policy freeze, validated final evaluator, one-time holdout score and final-results report remain team completion tasks.
