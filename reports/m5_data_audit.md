# M5 dataset selection and data audit

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


The project uses AutoGluon’s **`m5_1D`** release, restricted to California `FOODS_3` items from January 1, 2012 onward. This provides **4,548,856 daily unit-sales observations** at the SKU–store level across four stores.

## Phase 1 · Rules and dataset selection

For a target date `t`, use information available by the end of **`t − 14`**. Produce `y_hat` for forecast sales and `q` for stocking quantity. Report WAPE for the forecast and normalized stocking cost (NSC) for the decision. Include the required `q = y_hat` comparison alongside any alternative policy. The brief specifies NSC by name. Phase 7 uses provisional cost weights and normalization for development validation, recorded in the modeling report. [Project brief](../Topic3_Retail_Stock_Planning.pdf) · [Modeling validation report](../models/m5_phase7/validation_report.json)

Use chronological training and validation splits inside development. Reserve the last `round(0.10 × D)` days for one final evaluation. A test row is eligible when its target is valid and its series has a valid development observation. [Project brief](../Topic3_Retail_Stock_Planning.pdf)

The counts below come from the public daily Parquet files. A dated row is one daily position after expanding the aligned arrays. A valid label is a finite sales value.

| Daily config | Grain | Series | Dated rows / valid labels | Timeline days / median days per series | Covariates and selection decision |
| --- | --- | ---: | ---: | ---: | --- |
| `m5_1D` | SKU × store | 30,490 | 47,649,940 / 47,649,940 | 1,969 / 1,810 | Unit counts, SNAP schedule, calendar events, and recorded weekly prices. The California subset meets the target scale and retains SKU–store grain. |
| `favorita_stores_1D` | Product family × store | 1,579 | 2,665,352 / 2,665,352 | 1,688 / 1,688 | Holidays, number of items on promotion, and observed oil price. Family-level totals are too coarse for individual SKU stocking. |
| `rossmann_1D` | Store | 1,115 | 1,050,330 / 1,017,209 | 942 / 942 | Holidays, promotions, opening status, and observed customer counts. The target measures store turnover. |
| `rohlik_sales_1D` | SKU × warehouse | 5,390 | 4,960,929 / 4,007,367 | 1,402 / 1,046 | Holidays, closures, discounts, recorded availability, and orders. A workable second benchmark with 19.2% missing labels and predominantly fractional quantities. |

FEV’s benchmark covariate settings use its own protocol. For this project, use promotions and prices for the target date only if their plans are documented as available by the cutoff. Treat realized orders, oil prices, availability, and customer counts as historical outcomes. The project uses M5 alone. [AutoGluon catalog](https://huggingface.co/datasets/autogluon/fev_datasets#dataset-statistics) · [FEV schemas and tasks](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/tasks.yaml) · [M5 organizer documentation](https://github.com/Mcompetitions/M5-methods) · [Favorita competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) · [Rossmann turnover field](https://keg.cs.tsinghua.edu.cn/yuxiao/papers/cikm18-xian-restful.pdf) · [Rohlik organizer on realized orders](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/discussion/550416)

## Phase 2 · Schema and holdout

The cleaned Parquet has **3,292 product–store series**, **823 SKUs**, and **four stores**. The key is `(series_id, date)`, with `series_id` derived from `item_id` and `store_id` in the source. Each series has daily observations within its own published span. The date is stored as a date, sales as integers, flags as booleans, and recorded prices as floats. Cleaned dataset (`data/m5_1D_ca_foods_3_clean.parquet`)

| Property | M5 project subset |
| --- | --- |
| Timeline | January 1, 2012 through June 19, 2016 |
| `D` and `n_test` | 1,632 days and 163 days |
| Development | January 1, 2012 through January 8, 2016, 4,012,373 rows |
| Training | January 1, 2012 through November 27, 2015, 3,874,319 rows |
| Validation | November 28, 2015 through January 8, 2016, 138,054 rows |
| Final holdout | January 9 through June 19, 2016, 536,483 dated rows |
| First forecast cutoff | December 26, 2015 |
| Final eligibility | 535,781 eligible rows, with 702 rows excluded across five test-only series |

The latest 42 development days form the validation partition. For a fixed model at the first validation forecast origin, the training label cutoff is November 14, 2015. The test file is stored separately from the development files. The manifest lists the excluded series and confirms that each had zero valid development observations. Chronological split and eligibility manifest (`data/splits/manifest.json`)

### Column audit

The table covers every source column and its cleaned equivalent. Calendar availability here refers to documented schedules, and ambiguous fields follow the outcome-like rule. [Project brief](../Topic3_Retail_Stock_Planning.pdf) · [M5 organizer paper](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)

| Source → cleaned column | Type | Availability and treatment |
| --- | --- | --- |
| `id` → `series_id` | Static | Identifies the SKU–store series and is used as the history key. |
| `timestamp` → `date` | Known in advance | The target date is defined by the forecast schedule and supplies calendar features. |
| `target` → `units_sold` | Outcome-like | Observed sales are the label for `t` and enter predictors only through `t − 14`. |
| `item_id` | Static | Product identity is fixed for each series. |
| `store_id` | Static | Store identity is fixed for each series. |
| `dept_id` | Static | The department is always `FOODS_3` in this subset, so the field was removed during cleaning. |
| `cat_id` | Static | The category is always `FOODS` in this subset, so the field was removed during cleaning. |
| `state_id` | Static | The state is always `CA` in this subset, so the field was removed during cleaning. |
| `snap_CA` | Known in advance | The California SNAP calendar gives scheduled dates relevant to the selected stores. |
| `snap_TX` | Known in advance | The Texas SNAP schedule was removed from the California subset. |
| `snap_WI` | Known in advance | The Wisconsin SNAP schedule was removed from the California subset. |
| `event_National` | Known in advance when scheduled | Use only dates with a verified national holiday or event schedule by the cutoff. Omitted from the feature trial. |
| `event_Religious` | Known in advance when scheduled | Use only dates with a verified observance schedule by the cutoff. Omitted from the feature trial. |
| `event_Cultural` | Outcome-like under the project rule | The broad flag carries no announcement timestamp, so target-day knowledge remains unverified. |
| `event_Sporting` | Outcome-like under the project rule | The broad flag carries no announcement timestamp, so target-day knowledge remains unverified. |
| `sell_price` → `sell_price_observed` | Outcome-like | The weekly average is a recorded price with unverified advance publication. Use only records demonstrably available by the cutoff. |

M5 provides no separate promotion plan, stockout indicator, or inventory balance in this release. Sales are the observed target, and the cause of an individual zero is unspecified. [FEV task configuration](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/tasks.yaml)

### Development-only exploratory analysis

- **Sparsity and intermittency.** There are **1,810,691 zeros in 4,012,373 rows (45.1%)**. At least half the observations are zero for **1,522 of 3,287** development series. The median series has 47.2% zero days, and every development series records at least one sale.
- **Weekly seasonality.** Mean units per observed row are 2.71 on Monday, 2.44 Tuesday, 2.37 Wednesday, 2.40 Thursday, 2.72 Friday, 3.32 Saturday, and 3.45 Sunday. Sunday averages 45.3% above Wednesday.
- **Yearly seasonality.** Across complete calendar years 2012–2015, August averages 3.04 units per observed row and December averages 2.31. Median within-series correlation at the same weekday 52 weeks back is only 0.031, versus 0.022 at 50 weeks, so the pooled monthly pattern is stronger than the typical series’ year-to-year correlation.
- **Trend.** In the fixed cohort of 1,852 series present throughout 2012–2015, mean daily units fell from 3.63 in 2012 to 3.28 in 2013, 2.86 in 2014, and 2.58 in 2015. That is a 28.9% decrease on the same cohort.
- **Scale differences.** The 10th, 50th, and 90th percentiles of series-level mean daily sales are 0.35, 1.20, and 5.18 units. The highest-volume tenth of series account for **52.8%** of development units, which matters when interpreting pooled WAPE.
- **Missing values and outliers.** The development table has zero nulls across all 11 columns, duplicate series-date keys, gaps within series, or negative sales. The 99th percentile is 31 units, the 99.9th percentile is 84, and the maximum is 763. The 2,596 rows above 100 units were kept. Several high-volume days recur for the same product and store, and the source provides no evidence they are errors.

Reproduce these development statistics with `python3 scripts/audit_m5_data.py` from the project folder. Feature selection and its validation are recorded in the project log. [Audit script](../scripts/audit_m5_data.py) · [Project log](experiments.md)

## Phase 4 · Development-only cleaning

The audit verified all **4,012,373 development rows** and found zero missing or impossible targets, zero invalid or duplicate keys, and zero missing dates within the **3,287** observed series spans. Every development series has valid sales history. The existing training and validation files are the cleaned inputs. [Cleaning audit results](../reports/m5_cleaning_audit.json)

An observed target is valid when it is a finite, nonnegative whole number with a unique series and date key. Leave absent dates and missing targets unknown. Exclude invalid targets from fitting and scoring, and resolve ambiguous or duplicate keys before using them. Preserve observed zeros and the 2,596 valid sales observations above 100 units. Inventory and stockout indicators are unavailable, so the observed sales target can understate demand when a product was unavailable. The five series with zero valid development history were already flagged during splitting. [Cleaning decisions](experiments.md) · Split manifest (`data/splits/manifest.json`)

## Phase 5 · Feature availability

The engineered tables use target-date calendar fields and the SNAP schedule, static identities available by the cutoff, and historical sales through `t − 14`. Target encodings and scaling use training-only statistics available by the row’s cutoff. Validation uses the fixed November 14, 2015 snapshot. Price, promotion, and event fields whose advance timing is unverified are omitted. The feature manifest identifies the validated baseline predictors and the new candidates. Feature manifest (`data/features/manifest.json`) · [Phase 5 decisions](experiments.md)
