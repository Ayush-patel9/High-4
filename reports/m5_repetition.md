# Why M5 forecasts miss

We checked whether sales repeat for the same product and store at the 14-day horizon. The audit covers all **138,054 product/store/day records** in the November 28, 2015 to January 8, 2016 development validation block. We used the existing validation features and the frozen 21-feature M5 model.

![Probability of a positive sale by lag-14 sales, and the share of errors by actual units](figures/m5_repetition.png)

The left panel compares the chance of a sale with sales on the closest weekday available at the forecast date, 14 days back. The right compares each group’s share of total rows with its share of the frozen reference’s absolute error. Groups use actual sales for diagnosis after forecasting.

## What repeated

| Measure | Share |
| --- | ---: |
| Positive sales on the target day if sales were positive 14 days earlier | 67.1% |
| Positive sales on the target day if sales were zero 14 days earlier | 30.8% |
| Exact repeat across all rows | 43.4% |
| Two zero-sales days as a share of exact matches | 83.2% |
| Exact repeat among target days with positive sales | 15.1% |

Past sales help predict whether a sale will occur. The exact quantity is much less stable. About **31.8%** of rows switched between zero and positive sales compared with 14 days earlier.

## Where the reference lost accuracy

| Method | WAPE on the same rows |
| --- | ---: |
| Copy sales from 14 days earlier | 86.75% |
| Average the latest 28 available days | 74.60% |
| Frozen M5 LightGBM reference | 64.64% |

The reference missed by **1.25 units per row** on average when mean sales were **1.94 units**. It underforecast total sales by **20.56%**. Zero-sales rows were **51.9% of observations** and **20.1% of reference error**. Days with 10 or more units sold were **4.0% of observations** and **26.6% of error**. In that latter group, about **89.9% of the absolute error** came from predictions below actual sales.

Averaging reduces the effect of copying an unusually quiet or busy day. The frozen reference improves further by combining sales histories and date signals. The concentration of errors on busy days points to missed demand peaks. The data cannot tell us which peaks were caused by an event, a price or promotion change, or a change in stock availability. The fixed absolute-error objective favors the conditional median, which is consistent with lower aggregate predictions on skewed sales, but this audit does not isolate how much bias comes from that objective.

## Reproduce

Use the existing `data/features/validation.parquet` from the [development feature setup](../docs/reproduce.md#development-only-diagnostics) and install the report dependencies to regenerate the figure.

```sh
python scripts/audit_m5_repetition.py --plot reports/figures/m5_repetition.png
```

The script checks the feature dates, row count, cutoff, predictor order and the reproduced reference error. The [aggregate output](m5_repetition_audit.json) records the exact rates and error totals. No individual sales rows are added to GitHub.
