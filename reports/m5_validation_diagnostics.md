# Where the forecasts miss and what that costs

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


The latest development block covers 138,054 product–store days from November 28, 2015 through January 8, 2016. The stores recorded 267,839 units sold. The model was fitted through November 14, the first forecast cutoff. This block also informed feature selection, so these are development results. [Phase 7 validation scores](../models/m5_phase7/validation_report.json)

## Forecast errors

| Forecast | WAPE | Absolute error, units | Net forecast minus sales, units |
| --- | ---: | ---: | ---: |
| Global LightGBM | 64.64% | 173,142 | −55,061 |
| Trailing 28-day moving average | 74.60% | 199,813 | +16,609 |

LightGBM cut absolute error by about 26,672 units, yet forecast about 20.6% fewer units in total than stores sold. The moving average overpredicted by 6.2% overall. Net bias allows positive and negative errors to cancel. The shortage and excess columns below show how much of each occurred. All quantities are measured against observed sales. M5 lacks inventory and stockout indicators, so missed sales due to unavailable stock cannot be measured here.

## Stocking decisions

| Development block | Policy | Short units | Excess units | Provisional NSC |
| --- | --- | ---: | ---: | ---: |
| April and August tuning windows pooled | Stock the forecast | 258,202 | 129,978 | 1.0323 |
| | Add 0.25 units and round up | 176,892 | 291,145 | 1.0300 |
| | Round up the two-thirds quantile | 127,226 | 393,413 | 1.0347 |
| Latest validation | Stock the forecast | 114,101 | 59,040 | 1.0724 |
| | Add 0.25 units and round up | 76,649 | 145,403 | 1.1152 |
| | Round up the two-thirds quantile | 57,797 | 187,953 | 1.1333 |

On the latest block, the margin avoided about 37,452 short units and added about 86,363 excess units. At two cost units per shortage and one per excess, the extra stock cost more than the shortage reduction saved. The margin remains the policy chosen on the pooled earlier blocks. That pooled result does not establish which policy won in either individual window. New training runs record each tuning window’s cost breakdown in `tuning_folds[].policy_comparison`.

NSC here equals `(2 × short units + excess units) / observed units sold`. The brief names the metric and leaves the unit costs and denominator unspecified. The project adopts the existing 2:1 weights and observed-sales normalization as its evaluation convention. A change in relative costs also changes the target quantile and may change the selected margin. [Project brief, section 6](../Topic3_Retail_Stock_Planning.pdf)

## Store and product breakdown

Run the following from the repository root with the training split and row-level predictions from the same Phase 7 run. The model directory must also contain its validation report.

```sh
python scripts/analyze_m5_errors.py --model-dir models/m5_phase7_reproduced > reports/m5_validation_groups.csv
```

The script reads the dates and expected totals from the companion report. It groups each forecast three ways using history through November 14, 2015.

| Group | Definition |
| --- | --- |
| Store | The series’ California store ID. |
| Product sales volume | Units per observed product–store day, pooled across stores for the same SKU. Bands are below 1, 1 to below 5, and 5 or more. |
| Zero-sales frequency | Fraction of observed days with zero sales for the individual product–store series. Bands are below 25%, 25% to below 75%, and at least 75%. |

Within each grouping and model, rows are sorted by absolute error. Start with the largest `share_of_model_error` to find where a reduction would affect overall WAPE most. Negative `signed_error` identifies net underprediction. Group WAPE is total absolute error divided by actual units in that group. A blank WAPE means the group sold zero units. Each grouping covers the same observations, so adding shares across groupings would count an error multiple times.

The committed validation report contains aggregate scores. The group rankings require the locally generated prediction and training Parquets. [Error analysis script](../scripts/analyze_m5_errors.py)
