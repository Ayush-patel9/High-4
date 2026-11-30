# LightGBM diagnostic on a second retail dataset

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


The supplied Parquet contains 1,579 store/family series with timestamp, sales, promotions, oil and holiday arrays. Its schema matches Favorita-style store-family sales. The upload was subsequently verified against the official AutoGluon Favorita Stores 1D file, with an identical SHA256. SHA256 is recorded in [the results JSON](retail_transfer_40pct.json).

## Fixed experimental design

Select 632 complete series by sorting SHA256(id), equivalent to approximately 40.03% of series. These contain 1,066,816 of 2,665,352 daily observations, also approximately 40.03%. Preserve the complete timelines rather than sampling individual days. Split the last 10% of timeline days into test and the preceding 42 days into validation. Fit through 14 days before validation starts, leaving a 13-day gap after the final fitted day. Those gap observations are historical context only.

Use the M5 reference's exact 21 predictors and LightGBM configuration, with L1 objective, 63 leaves, learning rate 0.08, minimum leaf size 200 and 220 rounds. Fit new weights on this dataset. The saved M5 weights are not portable evidence of forecasting quality on another sales distribution. No parameter search, early stopping or selection from test results is performed. No outcome-derived encodings are used.

The latest sales features end at t−14. Test predictions may use earlier test sales once available at that cutoff. Promotions, oil and source holiday labels are excluded because their advance availability is not established. Fixed calendar holiday predictors inherited from M5 are retained for exact recipe consistency, although US Thanksgiving is not tailored to this dataset. Fractional sales are retained without rounding. This is a forecasting diagnostic, not a stocking-policy evaluation.

## Measured results

| Model | Training WAPE | Validation WAPE | Test WAPE |
|---|---:|---:|---:|
| LightGBM | 17.72% | 14.37% | 14.32% |
| Seasonal naive, lag 14 | 23.98% | 18.08% | 19.11% |
| Moving average, shifted 28 days | 30.42% | 26.87% | 23.95% |
| Per-series fitted mean | 42.74% | 33.35% | 34.45% |

Training spans January 1, 2013 through January 3, 2017, with 925,248 rows. Validation spans January 17–February 27, 2017, with 26,544 rows. Test spans February 28–August 15, 2017, with 106,808 rows. No evaluated rows were excluded for missing training history.

The model beats lag-14 seasonal naive by about 25.1% relative test WAPE and moving average by about 40.2%. Test mean absolute error is 74.87 against mean sales of 522.83, yielding 14.32% WAPE. Test zero-sales frequency is 7.45%. Training zero-sales frequency is 24.99% and its mean sales are lower, so a lower validation/test WAPE is not inherently an error. Historical mix and different periods affect the score.

## What this establishes

The same feature recipe and fixed model settings learn useful relationships and outperform simple baselines on this second dataset. This argues against a universally broken LightGBM setup or a metric implementation that always produces a high error. Raw lag-14 features were checked against date-aligned source values. Validation/test WAPE was independently recomputed from saved forecasts with Python math.fsum and matched.

It does not prove M5 demand is irreducibly unpredictable or that no M5-specific defect remains. This dataset is aggregated at store/product-family/day level, with much higher sales than M5's individual-product/store/day rows. Its test mean sales are 522.83 versus M5's 2.47, and zero frequency is 7.45% versus 42.35%. These are different prediction problems and target distributions. A category-level target sums many product demands, allowing some variation to average out. Do not present the lower score as an equal-grain improvement over M5 or a replacement for its required evaluation.

## Reproduction and checks

```powershell
python scripts/check_retail_transfer.py --source C:/Users/harsh/Downloads/train-00000-of-00001.parquet --output-dir models/retail_transfer_reproduction
python -m unittest discover -s tests
```

Use a fresh output directory. Models and row-level forecasts stay local. All 44 Python tests pass, including new fractional-sales handling and a future-sales perturbation test verifying that features for t do not change when observations after t−14 are modified. The source upload is read only. The experiment does not refit or rescore M5.
