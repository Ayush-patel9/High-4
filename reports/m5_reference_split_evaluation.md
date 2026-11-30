# Fixed LightGBM reference evaluation

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


On November 29, 2026, the user explicitly requested training, validation and final-test WAPE for LightGBM. This evaluation opens the previously reserved holdout. No training, hyperparameter selection, predictor changes or stocking-policy selection was performed using test outcomes.

The same saved Phase 7 point model, fitted through November 14, 2015, was used on all three partitions. The source checksum and frozen predictor provenance were verified before scoring. Validation exactly reproduces the committed reference result. The model checksum and full-precision metric totals are in [the machine-readable report](m5_reference_split_evaluation.json).

| Partition | Dates | Rows | WAPE | Mean units sold | Zero-sales rows |
|---|---|---:|---:|---:|---:|
| Training, in sample | 2012-01-01–2015-11-14 | 3,831,588 | 59.9448% | 2.8080 | 44.82% |
| Validation | 2015-11-28–2016-01-08 | 138,054 | 64.6439% | 1.9401 | 51.86% |
| Test | 2016-01-09–2016-06-19 | 535,781 | 60.0576% | 2.4730 | 42.35% |

The November 15–27 embargo rows are historical context, not model fitting rows or validation rows. Five series with no valid development observations contribute 702 test rows and are excluded, consistent with the original eligibility rule.

## Interpretation

WAPE is total absolute error divided by total sales, computed at product/store/day level. The training error of 6,449,533.9976 units is divided by 10,759,129 units sold. Validation error is 173,141.6674 over 267,839 units. Test error is 795,742.1477 over 1,324,964 units. Independent Python summation agrees with the shared NumPy metric implementation on all partitions.

Test WAPE is only 0.1129 percentage points above training WAPE. This does not show a large training-to-test overfitting gap. Training WAPE is still high, so overfitting alone cannot explain the error. This comparison cannot establish an irreducible-error bound or rule out underfitting and missing useful predictors. Validation has more zero-sales rows and lower average sales, making a fixed absolute error a larger percentage. Differences in sales mix and seasonality also matter.

The dataset is not shown to be corrupt by this score. WAPE of 60% does not mean that 60% of predictions are wrong or that model accuracy is 40%. For validation, mean absolute error is about 1.25 units while mean sales are 1.94 units, producing WAPE around 64.64%. A 10% WAPE would require mean absolute error of approximately 0.194 units at this grain. See [the broader accuracy audit](forecast_accuracy_analysis.md) for lag checks, aggregation effects and forecast bias.

## Dataset provenance

The source is the recommended [AutoGluon FEV collection](https://huggingface.co/datasets/autogluon/fev_datasets), configuration `m5_1D`. The collection explicitly lists M5 daily data. This project uses California stores, the FOODS_3 department and dates from January 1, 2012, comprising 823 products across four stores and 4,548,856 observed daily rows. It is a documented subset of that daily dataset.

The preparation script pins Hugging Face revision `c1ac4ab07c90fed2da7c54d320ee9ded72a74dfe`, path `m5/1D/train-00000-of-00001.parquet`. The local file matches SHA256 `69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599`.

## Forecast protocol and limitations

The model stays fixed throughout test. Each forecast for day t uses sales lags and rolling windows ending at t−14. Later test forecasts can use earlier test sales once those sales become available at the permitted cutoff. This is a rolling daily decision protocol, not a single forecast of the entire test period made before January 9. The model was not refitted on the full development set before test, so this is specifically the saved reference model's result, not the proposed ensemble's final score.

The holdout is now known. Any later model or policy choice informed by this result makes subsequent evaluations on this same period exploratory. Historical development reports describing an unopened holdout reflect their earlier execution dates and should be read with this status update.

Reproduce the fixed evaluation into a new output directory without tuning:

```powershell
python scripts/evaluate_m5_reference_splits.py --open-holdout --output-dir models/m5_reference_split_evaluation_reproduction
```

The source file must already exist under `data/m5_1D_autogluon.parquet`. Row-level test forecasts are written locally and are not committed.
