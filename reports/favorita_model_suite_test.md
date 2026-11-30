# Favorita final-test comparison across the project model suite

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


## Executive summary

Eight trained model families were fitted on Favorita training data and scored on the same final-test rows used by the teammate's `origin/feature/retail-transfer-check` LightGBM evaluation. **LightGBM L1 achieved the lowest WAPE, 14.770901%. Random Forest achieved the lowest provisional NSC, 0.220720.** The leading results are close: Random Forest's WAPE is 15.149261%, 0.378350 percentage points above LightGBM, while its stocking cost is lower under the project's provisional 2:1 shortage-to-excess ratio.

The test contains **106,808 store/family/day rows** for **632 series**, with **55,842,724.983893 observed sales units**. All models use the same selected series, test rows, feature columns, training sample, missing-value treatment, and nonnegative prediction clipping.

## Test results

| Model | WAPE (%) | MAE | RMSE | Bias (%) | Absolute error | Short units | Excess units | NSC | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM L1 | **14.770901** | 77.227117 | 313.438442 | −1.441329 | 8,248,473.894593 | 4,526,675.766677 | 3,721,798.127916 | 0.228770 | 6.40 |
| Random Forest | 15.149261 | 79.205305 | **307.010532** | +1.303839 | 8,459,760.230665 | **3,865,830.579665** | 4,593,929.651000 | **0.220720** | 43.10 |
| Histogram Gradient Boosting | 15.693971 | 82.053227 | 346.703438 | −2.023269 | 8,763,941.081477 | 4,946,894.807401 | 3,817,046.274076 | 0.245526 | 58.94 |
| Decision Tree | 17.432620 | 91.143454 | 338.967467 | +2.355135 | 9,734,850.084279 | 4,209,839.164333 | 5,525,010.919946 | 0.249714 | 9.08 |
| XGBoost | 18.608434 | 97.290996 | 502.686069 | −7.983004 | 10,391,456.656199 | 7,424,691.887534 | 2,966,764.768665 | 0.319042 | 8.31 |
| PCA + Ridge | 19.096685 | 99.843734 | 330.476051 | +3.973498 | 10,664,109.522632 | 4,222,600.046819 | 6,441,509.475813 | 0.266583 | **1.45** |
| Gradient Boosting | 19.977651 | 104.449709 | 530.170881 | −11.230412 | 11,156,064.528489 | 8,713,716.207365 | 2,442,348.321124 | 0.355817 | 122.84 |
| AdaBoost | 23.122856 | 120.893872 | 363.868118 | +3.446801 | 12,912,432.709280 | 5,493,822.461556 | 7,418,610.247723 | 0.329609 | 129.83 |

MAE and RMSE are in sales units per row. Bias is `(sum(predictions) − sum(actuals)) / sum(actuals)`; positive means net overforecasting. Short and excess totals score continuous nonnegative predictions as quantities (`q = y_hat`), consistent with the project's comparison convention. NSC is `(2 × short units + excess units) / actual sales`; lower is better. WAPE and NSC use the exact fractional-sales denominator, not rounded unit totals. Fit times are machine-specific and are included as context only.

## Interpretation

- **Accuracy winner:** LightGBM has the lowest aggregate absolute error and WAPE. Its 14.770901% WAPE is 0.378350 percentage points below Random Forest and 0.923070 points below Histogram Gradient Boosting.
- **Cost winner under the stated assumption:** Random Forest has the lowest NSC (0.220720), approximately 0.008050 below LightGBM. It has fewer shortage units, although it has more excess units. This ranking depends on the provisional 2:1 cost ratio and continuous-quantity convention; a different cost ratio or integer-stock policy can change it.
- **Underforecasting:** Gradient Boosting has the largest negative bias (−11.230412%) and the highest shortage total (8.71 million), contributing to the highest NSC. XGBoost also underforecasts by 7.983004%.
- **Overforecasting:** PCA + Ridge has positive bias of 3.973498% and over 6.44 million excess units. AdaBoost's positive bias is 3.446801%, with the largest excess total (7.42 million).
- **Large-error sensitivity:** Random Forest has the lowest RMSE (307.010532), while Gradient Boosting and XGBoost have the largest RMSE values. These models make some comparatively large row-level errors even when their aggregate WAPE is moderate.
- **Runtime:** PCA + Ridge fit fastest (1.45 seconds); AdaBoost and Gradient Boosting took about 130 and 123 seconds respectively on this machine. Random Forest's model was largest at 9,621,228 bytes; the full timing and model-size values are in the JSON report.

The model with the best WAPE is not automatically the best inventory policy. The NSC comparison is a separate view of the same point forecasts under one assumed cost ratio, and no policy rounding or safety-stock calibration was selected on this test set.

## Dataset and evaluation protocol

### Data source and selected scope

- Dataset: AutoGluon FEV `favorita_stores` configuration `1D`, from the URL in the [machine-readable results](favorita_model_suite_test.json).
- Source SHA-256: `67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b`.
- Full source: 1,579 series and 2,665,352 daily rows, January 1, 2013–August 15, 2017.
- Series selection matches the teammate's branch: order IDs by `sha256(id), id` and select the first `round(0.40 × 1,579) = 632` series (40.0253%). This produces 1,066,816 selected daily rows across the full timeline.
- The model test partition is February 28–August 15, 2017 (169 calendar days). It contains 106,808 rows; no test rows were excluded.

### Training and forecast protocol

- Training labels end on January 3, 2017, fourteen days before the January 17 start of the 42-day validation block. There are 925,248 available selected-series training rows through that cutoff.
- Each model uses the same seeded (`42`) uniform sample of 250,000 training rows, matching the cap in the existing project model-family benchmark. This is a shared comparison sample; it is not a full-data refit.
- One fixed model per family is trained. Test labels do not influence fitting, parameter choice, or model selection.
- Forecasts are daily and rolling. The features for target date `t` end at `t − 14`; earlier observed sales may be used when they are at least 14 days before the forecast target.
- Observed target values for the test period are used only for final metric scoring and as historical inputs after they pass the 14-day cutoff. Realized promotion, oil, and source holiday arrays are not used.
- Each estimator receives unavailable feature values as `−1`; predictions are clipped below at zero. All eight see the same 21 predictors listed in the JSON results.

### Model settings

Settings are unchanged from `scripts/benchmark_retail_models.py` and were applied without tuning on this holdout:

| Family | Configuration |
| --- | --- |
| PCA + Ridge | Median imputation; standard scaling; PCA retaining 95% variance with full SVD; Ridge `alpha=10`. |
| Decision Tree | `max_depth=18`, `min_samples_leaf=100`, `max_features=0.85`, seed 42. |
| Random Forest | 60 trees; `max_depth=18`, `min_samples_leaf=60`, `max_features=0.75`, `max_samples=0.8`, 6 jobs, seed 42. |
| AdaBoost | 35 estimators; learning rate 0.05; linear loss; depth-4 tree base learner with 100 minimum leaf samples; seed 42. |
| Gradient Boosting | Huber loss; 60 estimators; learning rate 0.05; depth 3; `min_samples_leaf=100`, `max_features=0.8`, `subsample=0.8`, seed 42. |
| Histogram Gradient Boosting | Absolute-error loss; 120 iterations; 31 leaf nodes; `min_samples_leaf=100`, L2 regularization 2; early stopping disabled; seed 42. |
| XGBoost | Absolute-error objective; 180 estimators; depth 7; learning rate 0.05; `min_child_weight=100`, row/column subsampling 0.8, L2 2; histogram tree method; 6 jobs, seed 42. |
| LightGBM L1 | L1 objective; 220 rounds; 31 leaves; learning rate 0.05; minimum leaf size 250; L2 2; 6 threads; deterministic seed 42. |

## Comparison with the teammate's LightGBM result

The teammate's `origin/feature/retail-transfer-check` branch reports **14.320537% test WAPE** on these same test dates and the same selected 632-series sample. Their LightGBM configuration uses 63 leaves, learning rate 0.08, minimum leaf size 200, and all 925,248 available training rows. The LightGBM L1 result here is **14.770901%**, using the existing project family-benchmark configuration and the shared 250,000-row sample. The difference is 0.450364 percentage points; it reflects different model settings and training volume, so it should not be attributed to a dataset or scoring discrepancy.

## Limitations

- The run covers the same 40.0253% series sample as the teammate's diagnostic, not all 1,579 source series.
- The 250,000-row cap trades training-data volume for a consistent, practical comparison across the full model suite. The teammate's LightGBM uses more than three times as many fit rows.
- The 2:1 underage-to-overage cost ratio is a provisional project convention. There is no inventory/stockout ground truth in the source, and observed sales can understate demand.
- Fractional source sales are retained. The NSC values here use continuous predictions and do not represent a deployable whole-unit stocking policy.
- This test period has now been evaluated across model families. Any subsequent selection or tuning informed by these results is exploratory on this holdout.

## Reproducibility and files

The exact per-model metrics, source provenance, model timings, and feature names are in [favorita_model_suite_test.json](favorita_model_suite_test.json). Row-level test forecasts remain in the local ignored output directory `models/favorita_model_suite_test_20261130_v3/`. Re-run the evaluator with a fresh output directory:

```powershell
python scripts/evaluate_favorita_model_suite.py `
  --source data/favorita_stores_1D_autogluon.parquet `
  --output-dir models/favorita_model_suite_test_reproduction
```
