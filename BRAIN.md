# M5 project log

The stock planning project uses daily Walmart sales for `FOODS_3` items at the four California stores. The cleaned data has one row per item, store, and date, with `units_sold` as the target. It covers January 1, 2012 through June 19, 2016.

## Cleaning decisions

| Decision | Why |
| --- | --- |
| Read the previously flattened project subset and preserve it alongside the original AutoGluon Parquet. | Both inputs remain available for checking the work and recovering any source field. |
| Remove `state_id`, `dept_id`, and `cat_id` from the cleaned table. | Their values are fixed within this subset at `CA`, `FOODS_3`, and `FOODS`. The cleaning script checks this scope before writing. |
| Keep `snap_CA` and remove `snap_TX` and `snap_WI`. | The retained flag describes benefit eligibility in the stores' own state. |
| Rename `id` to `series_id` and `sell_price` to `sell_price_observed`. | The first name identifies a product–store series. The second identifies recorded weekly prices so their timing can be checked before modeling. |
| Preserve all 4,548,856 sales rows and their original quantities. | The keys are unique and the targets are valid integers. Observed zeros and high-volume days are part of the sales history. |
| Preserve each series' original start date and daily records. | Every series is continuous between its first and last observations. Filling dates before introduction would invent sales labels. |
| Sort by store, item, and date, and write compressed Parquet. | Each series is easy to inspect in date order, and the file retains its original data types. |

The development window contains **4,012,373 rows**, including **1,810,691 zero-sales days** (45.1%). The median is 1 unit, the 99th percentile is 31 units, and the maximum is 763 units. Several of the largest observations occur on different dates for the same product and store. There was no documented source error that justified clipping them. Development prices were finite and positive, and the retained calendar fields had no missing values.

## Feature timing and holdout

| Input | Timing for a forecast on day `t` |
| --- | --- |
| `series_id`, `item_id`, `store_id` | Static identifiers. |
| `date`, `snap_CA`, event flags | Use calendar features and schedules available by the end of `t − 14`. Verify timing for event flags with uncertain announcement dates. |
| `units_sold` | The target on day `t`. Use historical sales for predictors through `t − 14`, with date-based lags and trailing windows ending at that cutoff. |
| `sell_price_observed` | Recorded weekly price. Use it only after verifying the record was available by the cutoff. Use completed weeks with confirmed availability, or omit price from the baseline. |

The final 10% holdout is **January 9 to June 19, 2016**, inclusive, covering **163 days**. Its first forecast uses information available through **December 26, 2015**. The cleaned table retains all five test-only series for traceability. Apply the brief's eligibility rule during scoring, which leaves **535,781 eligible test rows**. Cleaning decisions used development observations and the known project scope. Checks on the full output were limited to integrity and holdout eligibility. [Project brief](Topic3_Retail_Stock_Planning.pdf)

## Reproduce the cleaning

The verified cleaned Parquet (`data/m5_1D_ca_foods_3_clean.parquet`) is in the project’s data folder. A full key-by-key comparison found zero differences in retained values. Both source files still match their pre-cleaning checksums.

Run the script from the project folder in a Python environment with DuckDB installed. It reads the existing flat subset and validates the cleaned Parquet before publishing it. If the output path already exists, the script stops so it cannot overwrite an existing file.

```sh
python3 scripts/clean_m5.py --output data/m5_1D_ca_foods_3_reproduced.parquet
```

The script uses the published cleaned file’s path by default. Use `--output` to choose a new filename when reproducing it. [Cleaning script](scripts/clean_m5.py)

## Dataset selection and exploratory analysis

The daily FEV shortlist includes M5, Favorita, Rossmann, and Rohlik. M5 is the selected dataset because it provides SKU–store unit counts with a multi-year history. Favorita's FEV series represent product families and Rossmann's represent store turnover. Rohlik is a credible second benchmark with missing and predominantly fractional sales labels. The audit report records the schemas, daily record counts, holdout, column types, and development-only analysis. [Dataset selection and data audit](reports/m5_data_audit.md)

## Chronological split

The training and validation files together contain all **4,012,373 development rows**. Validation is the most recent 42 development days, matching the last feature-selection window. The final holdout is stored in its own directory. The development audit and feature-selection scripts read the training and validation files directly.

| Partition | Inclusive dates | Days | Rows |
| --- | --- | ---: | ---: |
| Training (`data/splits/development/train.parquet`) | January 1, 2012 to November 27, 2015 | 1,427 | 3,874,319 |
| Validation (`data/splits/development/validation.parquet`) | November 28, 2015 to January 8, 2016 | 42 | 138,054 |
| Final holdout (`data/splits/holdout/test.parquet`) | January 9 to June 19, 2016 | 163 | 536,483 |

For a model fixed at the first validation forecast origin, fit with labels through **November 14, 2015**, which gives **3,831,588** available training rows. Labels dated November 15–27 are stored in the chronological training partition. They become available as history for later validation forecasts only when their dates fall within the applicable 14-day cutoff.

The holdout retains every dated row. The `evaluation_eligible` flag identifies the **535,781** rows with a valid target and at least one valid development observation for their series. Five series first appear in the holdout, accounting for all **702** excluded rows. The manifest records each series, first test date, number of excluded rows, and exclusion reason. The two eligibility fields in the holdout are for evaluation bookkeeping. Split manifest (`data/splits/manifest.json`)

To reproduce the partitions in a new directory, run `python3 scripts/split_m5_data.py --output-dir data/splits_reproduced` from the project folder. [Split script](scripts/split_m5_data.py)

## Phase 4 development-only cleaning

The Phase 4 audit read the training and validation Parquets. All **4,012,373 rows** had valid sales targets. All **3,287 development series** had usable history. The audit found zero null values, invalid keys, duplicate keys, gaps within observed series spans, or impossible recorded prices. The existing development files were retained as the cleaned inputs. [Phase 4 audit results](reports/m5_cleaning_audit.json)

| Case | Cleaning rule |
| --- | --- |
| Missing dates and values | An absent series-date or missing sales value means unknown sales. Leave it missing, use calendar-date lags, and preserve each series’ first observed date. A recorded zero remains zero. |
| Invalid sales or keys | A valid target is a finite, nonnegative whole number on a uniquely identified product–store date. Flag missing, negative, fractional, or nonfinite targets and exclude them from fitting and scoring. Resolve missing or conflicting keys before using those rows. Treat nonfinite or nonpositive recorded prices as missing covariates. |
| Outliers | Preserve valid large sales values. Review the source before correcting a spike. The audit counted **2,596** rows above 100 units, with a maximum of **763**. The 100-unit threshold is descriptive. |
| Stockouts | Preserve the **1,810,691** recorded zero-sales rows. The release lacks inventory and stockout indicators, so a zero can reflect either no demand or product unavailability. The target and evaluation describe observed sales, and some unmet demand may be hidden. |
| Series without usable history | Flag series with zero valid development observations. The development partitions contain zero such series. Phase 3 identified five test-only series and flagged their 702 holdout rows as ineligible. The Phase 4 audit used the development partitions exclusively. |

Run `python3 scripts/audit_m5_data.py --cleaning-only` to repeat the checks. [Cleaning checks](scripts/audit_m5_data.py) · Existing test eligibility (`data/splits/manifest.json`)

## Feature selection

The initial feature trial kept **17 predictors**. They preserve sales history through the 14-day cutoff, calendar effects, and a small set of annual-history features.

| Kept group | Predictors |
| --- | --- |
| Recent sales lags | Sales on `t − 14`, `t − 21`, `t − 28`, `t − 42`, and `t − 56`. |
| Rolling sales history | 7-, 28-, and 56-day trailing means, plus 28-day standard deviation, nonzero sales share, and observed-day count. Every window ends on `t − 14`. |
| Calendar | Day of week, month, day of month, and California SNAP flag. |
| Annual history | Sales on `t − 364` and a 15-day mean spanning `t − 371` through `t − 357`. |

The trial also evaluated item and store IDs as model inputs and historical sales of the same SKU at other stores. Removing the IDs improved pooled WAPE. Retaining other-store history alongside the four selected groups gave the best score at **63.29%**. The 17-feature set reached **63.36%** and was within the predefined limit of **0.10 percentage points pooled** and **0.25 points per fold**. The two peer-store columns were dropped on that basis. Series IDs remain available for grouping histories. Recorded prices and event flags were omitted from the trial because their advance availability requires verification.

| Configuration | Pooled development validation WAPE |
| --- | ---: |
| Same-weekday sales on `t − 14` | 80.45% |
| Trailing 28-day mean ending at `t − 14` | 70.79% |
| LightGBM with all 21 candidate predictors | 64.04% |
| LightGBM with the best-scoring 19 predictors | 63.29% |
| LightGBM with the selected 17 predictors | **63.36%** |

Selection used three 42-day validation windows starting April 4, August 8, and November 28, 2015, with **411,978 eligible rows** total. Each model fit used only labels available by the first forecast cutoff for that fold. For runtime, every comparison used the same deterministic sample of about one-sixth of each fold's eligible training rows. Categories were fitted on the fold's training sample. Validation scoring used all eligible rows, and WAPE was pooled by summing absolute errors and actual units across folds. The January 9, 2016 final holdout was excluded before building features.

A synthetic timing check verified that changing sales after `t − 14` leaves feature values unchanged. The same check covered missing dates, exact lag alignment, rolling-window boundaries, and the cross-store calculations. Historical lags remain missing where a series had no observation for the requested date.

Run `python3 scripts/select_m5_features.py` in an environment with DuckDB, LightGBM, NumPy, and pandas to reproduce the comparison. The script prints JSON to standard output. [Selection script](scripts/select_m5_features.py) · [Selected features and per-fold scores](reports/m5_feature_selection.json)

## Phase 5 feature engineering

The engineered tables preserve the **17 validated predictors** as the baseline and include **25 additional candidates** for later validation. Use the manifest’s `selected_predictors` list when fitting the baseline. The label, series keys, and cutoff fields provide training or bookkeeping data. Feature manifest (`data/features/manifest.json`)

| Partition | Target dates | Rows |
| --- | --- | ---: |
| Training features (`data/features/train.parquet`) | January 1, 2012 through November 14, 2015 | 3,831,588 |
| Validation features (`data/features/validation.parquet`) | November 28, 2015 through January 8, 2016 | 138,054 |

The training feature file ends at the first validation forecast's information cutoff. November 15–27 stays available as source history for validation dates whose individual cutoffs permit those observations.

| Feature family | What was built and why |
| --- | --- |
| Sales lags | Exact calendar-day lags at 14, 21, 28, 35, 42, 56, and 364 days give recent, weekly aligned, and prior-year signals. Gaps remain missing. |
| Rolling sales | 7-, 28-, and 56-day trailing means plus 28-day standard deviation, zero fraction, nonzero fraction, and observation count. Recent windows end at `t − 14`. Fractions use observed sales days as the denominator. The prior-year mean uses days `t − 371` through `t − 357`. |
| Calendar and scheduled benefits | Day of week, month, day of month, day of year, ISO week, California SNAP, and date-derived flags for New Year’s Day, Independence Day, Thanksgiving, and Christmas. Payroll dates and the source’s broadly grouped event flags lack verified lead times for this implementation. |
| Price and promotions | Planned prices, relative planned prices, and promotion flags require a schedule available at the forecast cutoff. The dataset provides recorded weekly prices and lacks a verified advance plan, so those features are omitted. |
| Static encodings | Item and store codes come from training categories available by the preprocessing cutoff. Unseen IDs use code `-1`. The product category is fixed at `FOODS` and has code `0` throughout the project subset. |
| Target encoding and scaling | Item and store sales means use expanding training targets with a 20-observation global-mean prior. Standardized versions of 12 sales features use expanding training means and population standard deviations. Raw values remain available for the tree baseline. |

For a row dated `t`, fitted statistics stop at the earlier of **`t − 14`** and **November 14, 2015**. Training rows receive their own expanding snapshot. All validation rows use the frozen November 14 training snapshot, while raw lags and rolling features use the sales available by their own forecast dates. Unavailable history remains missing. Final-test transformation is deferred to final evaluation. The reusable transform accepts a fixed training cutoff and supports rows without observed targets.

Five automated tests cover outcome shifts after the cutoff, the exact `t − 14` boundary, row-specific and frozen preprocessing, missing history, unseen IDs, unlabeled rows, and calendar flags. A full comparison against development inputs also verified the saved labels and the 14-, 35-, and 364-day lags.

Run the following from the project folder in an environment with DuckDB installed.

```sh
python3 scripts/build_m5_features.py --output-dir data/features_reproduced
python3 -m unittest discover -s tests -v
```

[Feature builder](scripts/build_m5_features.py) · [Automated leakage tests](tests/test_m5_feature_leakage.py)

## Phase 6 final feature selection

The final model input is the ordered `selected_features` list in the frozen feature-selection report. It contains **21 predictors**. The cutoff audit kept the target, keys, timestamps, and cutoff metadata out of the predictor matrix. Recorded prices and unverified price, promotion, and raw event schedules were ineligible. A training-only check confirmed that the 28-day zero fraction duplicates the nonzero share and that the category code is constant. Those two columns were removed before fitting. [Frozen feature list and validation results](reports/m5_final_feature_selection.json)

I reused the fixed LightGBM configuration from the initial selection and fitted every trial on all **3,831,588** training rows through **November 14, 2015**. Every trial was scored on the same **138,054** validation rows from **November 28, 2015 through January 8, 2016**. The selection rule chose the fewest predictors within 0.10 percentage points of the best validation WAPE.

| Configuration | Predictors | Validation WAPE |
| --- | ---: | ---: |
| Previously selected baseline | 17 | 66.16% |
| Baseline plus 35-day lag | 18 | 66.25% |
| Baseline plus extended calendar | 23 | 65.25% |
| Baseline plus item and store codes | 19 | 66.60% |
| Baseline plus item and store target encodings | 19 | 66.38% |
| Baseline plus standardized sales features | 29 | 66.30% |
| All audited feature groups | 40 | 65.90% |
| **Frozen set after pruning zero-gain predictors** | **21** | **65.25%** |

The extended-calendar trial improved validation WAPE by **0.90 percentage points**. Its trees used neither California SNAP nor Independence Day. Removing both and refitting reproduced the same validation WAPE. The frozen set adds day of year, ISO week, New Year’s Day, Thanksgiving, and Christmas to the previous baseline and drops SNAP. Rolling sales means had the highest split gains in the selected tree model. The final holdout remained unopened throughout feature selection.

Run `python3 scripts/freeze_m5_features.py` in an environment with DuckDB, LightGBM, NumPy, and pandas to reproduce the trials and frozen list. The script prints the report as JSON. [Phase 6 selection script](scripts/freeze_m5_features.py)

## Phase 7 modelling and stocking policies

Each product–store forecast uses one global LightGBM model trained directly for a **14-day horizon**. For a target date `t`, the model receives the frozen Phase 6 predictors for end of day `t − 14`. The forecast uses observed historical sales available at that cutoff. Each fit uses training labels available by its first forecast origin.

| Comparison | Forecast definition |
| --- | --- |
| Seasonal naive | Sales on the same weekday two weeks earlier, `t − 14`. |
| Moving average | The mean of observed sales in the 28-day window ending on `t − 14`. |
| Per-series average | Each series’ mean over the training history available at the start of the validation window. This also supplies the missing-history fallback for both other baselines. |
| Global LightGBM | One pooled model over all product–store series, fitted with absolute-error loss and clipped at zero for prediction. |

Hyperparameters and stocking policies were tuned on the two older development windows, **April 4–May 15, 2015** and **August 8–September 18, 2015**, with fits through March 21 and July 25. The model search compared three tree configurations at 80, 140, and 220 rounds using pooled WAPE. The latest development comparison covers **November 28, 2015–January 8, 2016**, with its two models fitted through November 14. The latest block also informed Phase 6 feature selection.

The brief leaves the NSC formula and cost weights unspecified. For this validation run, the provisional NSC is `(2 × total short units + total excess units) / total observed units sold`. The equal policy uses `q = y_hat`. The safety policy adds a validation-tuned constant to the point forecast and rounds up. The separate quantile model uses the cost-implied critical ratio `2 / (2 + 1) = 2/3` and rounds its predicted quantity up. The policy selection uses the two older development windows.

The best pooled tuning WAPE was **61.99%** with **63 leaves**, at least **200 training rows per leaf**, a learning rate of **0.08**, and **220 rounds**. The comparison fits used all **3,831,588** eligible training rows and scored **138,054** validation rows.

| Forecast on the latest validation block | WAPE | Provisional NSC with `q = y_hat` |
| --- | ---: | ---: |
| Seasonal naive | 86.75% | 1.2943 |
| Moving average | 74.60% | 1.0880 |
| Per-series average | 101.97% | 1.3667 |
| **Global LightGBM** | **64.64%** | **1.0724** |

| LightGBM stocking policy | Pooled tuning NSC | Latest validation NSC |
| --- | ---: | ---: |
| `q = y_hat` | 1.0323 | **1.0724** |
| `ceil(y_hat + 0.25)` | **1.0300** | 1.1152 |
| Rounded-up 2/3 quantile | 1.0347 | 1.1333 |

The safety margin was selected by the earlier-window calibration and is recorded in `q_selected`. The latest validation block favored `q = y_hat` for cost. The safety-margin and quantile policies reduced shortage units on that block and increased excess stock under the assumed cost weights. The saved predictions keep all three policies for comparison. The final holdout remains reserved for final evaluation.

Reloading both saved LightGBM models reproduced the forecast values and quantile quantities. Recomputing metrics from the prediction Parquet reproduced the reported WAPE, provisional NSC, and 14-day cutoffs.

Run `python3 scripts/train_m5_models.py --output-dir models/m5_phase7_reproduced` with DuckDB, LightGBM, NumPy, and pandas installed. The stock cost weights can be supplied with `--underage-cost` and `--overage-cost`. [Modeling script](scripts/train_m5_models.py) · [Validation report](models/m5_phase7/validation_report.json) · Validation predictions (`models/m5_phase7/validation_predictions.parquet`) · [Point model](models/m5_phase7/point_model.txt) · [Quantile model](models/m5_phase7/quantile_model.txt)

## Ensemble and dashboard follow-up

The forest and shared-history challengers did not replace the Phase 7 reference. Round 3 of the ensemble experiments improved six-fold pooled WAPE from 64.00% to 62.93%, and latest-block WAPE from 64.64% to 63.41%. Round 1 achieved lower provisional NSC than Round 3 on the latest block. The team still needs to freeze the forecast and stock-policy choices before opening the reserved holdout. [Ensemble report](reports/m5_ensemble_results.md)

The dashboard keeps the store/date views on Phase 7 aggregates. The Models view reads a bundle generated from the committed aggregate development reports, preserving the distinction between filterable reference predictions and all-store ensemble scores. The [project handoff](reports/project-handoff.md) links each completed stage and records the decisions still open.
