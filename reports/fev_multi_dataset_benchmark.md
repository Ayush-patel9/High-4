# Superseded development comparison

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


**Status: invalid for final model comparison.** This historical run filtered embargo-gap rows before computing SQL window features. That removed permitted lag/rolling history. Its numbers below are retained as an experiment record only. The corrected shared-feature rerun is reported in [final_report.md](final_report.md).

## Dataset choice and protocol

The Topic 3 brief permits one to three datasets from the recommended AutoGluon FEV repository and requires the `1D` configuration. We now use two related retail datasets: the M5 California `FOODS_3` product/store scope and Favorita Stores `1D`. M5 remains the project’s detailed item/store stock-planning case. Favorita adds a separate retail panel to check whether model and error patterns transfer.

Both datasets use the same 17 predictors: six target lags, three rolling sales means, a rolling standard deviation, a rolling nonzero rate, observed-history count, and five calendar values. Every sales-derived predictor ends at `t − 14`. Realized target-date promotion/oil values are excluded because their 14-day advance availability is unverified. All eight estimators use the same fixed model settings, the same 250,000-row deterministic training sample cap, the same WAPE/bias/provisional-NSC metrics, and the same feature-ablation, efficiency, and error-analysis procedures.

For each panel, the final 10% of dates is reserved without materializing or scoring its target labels. Validation is the immediately preceding 42-day block; training labels stop 14 days before validation begins.

| Dataset | Series and panel | Training cutoff | Validation window | Reserved holdout starts |
| --- | ---: | --- | --- | --- |
| M5 `m5_1D`, CA `FOODS_3` | 3,287 series; 4,012,373 development rows | Nov 14, 2015 | Nov 28, 2015–Jan 8, 2016 | Jan 9, 2016 |
| Favorita `favorita_stores_1D` | 1,579 series; 2,398,501 materialized development rows | Jan 3, 2017 | Jan 17–Feb 27, 2017 | Feb 28, 2017 |

The two validation windows are from different years and the target series have different aggregation levels. WAPE is calculated within each dataset; comparing its percentage across datasets is informative but not a controlled estimate of dataset quality.

## Model comparison

| Model | M5 WAPE | Favorita WAPE |
| --- | ---: | ---: |
| PCA + Ridge | 92.83% | **26.71%** |
| Decision Tree | 76.55% | 35.06% |
| Random Forest | 77.69% | 31.40% |
| AdaBoost | 82.81% | 31.22% |
| Gradient Boosting | 76.51% | 45.90% |
| Histogram Gradient Boosting | **71.87%** | 38.01% |
| XGBoost | 72.91% | 39.28% |
| LightGBM L1 | 72.31% | 39.26% |

The best common-pipeline sample model is Histogram Gradient Boosting on M5 and PCA + Ridge on Favorita. The same model family does not win on both datasets. The existing M5-specific Round 3 ensemble still scores 63.41% on its development validation window; it uses richer M5-specific features and should not be compared as if it had used this shared 17-feature pipeline.

Favorita’s lower WAPE does **not** mean M5 is corrupted or the project chose the wrong source. Favorita series aggregate sales at a different level, and the validation period differs. M5’s long tail of sparse item/store series makes daily errors much harder to control. A single-dataset comparison cannot isolate those factors.

## Selected analysis A: feature ablation

The five shared calendar fields were removed and each model was refit.

| Model | M5 WAPE change without calendar | Favorita WAPE change without calendar |
| --- | ---: | ---: |
| PCA + Ridge | +2.54 pp | +2.29 pp |
| Decision Tree | +1.58 pp | −2.48 pp |
| Random Forest | +1.06 pp | −1.11 pp |
| AdaBoost | +0.17 pp | −0.13 pp |
| Gradient Boosting | +0.42 pp | −1.34 pp |
| Histogram Gradient Boosting | +0.36 pp | −3.03 pp |
| XGBoost | +1.67 pp | −0.56 pp |
| LightGBM L1 | +0.51 pp | −0.22 pp |

Positive means WAPE increased after calendar features were removed. Calendar features help every M5 model, though by different amounts. On Favorita they help PCA + Ridge, while most tree models did slightly better without them. That difference warrants dataset-specific follow-up before adding more holiday adjustments.

## Selected analysis E: error analysis

The best shared-pipeline M5 model, Histogram Gradient Boosting, has **82.6% WAPE at CA_4** versus 69.4%–72.4% at the other three stores. Its lowest-volume third has 99.5% WAPE; the highest-volume third has 65.0%. Series with at least 75% zero-sales days have 98.8% WAPE, versus 62.3% below 25% zero-sales days.

The best shared-pipeline Favorita model, PCA + Ridge, has 20.3% WAPE on its high-volume third. Its low-volume third has 1,118.6% WAPE, and series with at least 75% zero-sales days have 8,821% WAPE. Those very large percentages arise because the groups have extremely small actual-sales denominators; they do not imply similarly large shares of total units. The dashboard lets users inspect the actual-unit totals alongside WAPE for each store, volume/sparsity group, and validation date.

## Selected analysis C: efficiency

Training and inference times are measured on the same capped sample and validation period within each dataset. On M5, Histogram Gradient Boosting trained in 6.7 seconds and LightGBM in 4.5 seconds; the former had the best shared-pipeline WAPE. On Favorita, PCA + Ridge trained in 1.2 seconds and was also the most accurate. AdaBoost took about 74–103 seconds and Gradient Boosting 51–80 seconds without leading either dataset. Model sizes and exact timings are in the machine-readable report and dashboard.

## Limitations and interpretation

- This comparison demonstrates method differences; it does not prove that Favorita is inherently easier. The periods, target scales, series levels, and M5 subset differ.
- M5 records observed sales but has no inventory/stockout labels. True demand during stockouts is unobserved.
- WAPE can be extremely high for dates or groups with very few actual units. Always show actual-unit totals and absolute-error units beside per-group WAPE.
- The 2:1 shortage/excess cost used for NSC is provisional because the assignment does not specify weights.
- The benchmark’s shared features intentionally exclude target-date promotions, oil prices, and event values whose advance availability is not verified.
- No final holdout labels were materialized or scored.

## Reproduction

The Favorita source file can be fetched and hash-verified with:

```sh
python scripts/fetch_fev_favorita_1d.py
```

Then prepare and benchmark both datasets:

```sh
python scripts/prepare_fev_daily_development.py --output-dir data/fev_daily_development_run
python scripts/build_fev_daily_features.py --data-dir data/fev_daily_development_run
python scripts/benchmark_fev_daily.py --data-dir data/fev_daily_development_run --output-dir models/m5_accuracy_improvement/comparison_multi_dataset_run
python scripts/export_development_comparison.py --input-report models/m5_accuracy_improvement/comparison_multi_dataset_run/report.json
```

The current local source is the recommended Hugging Face FEV daily parquet. Generated panels, predictions, and model artifacts are under ignored `data/` and `models/` directories. The exported dashboard bundle contains development validation summaries only.
