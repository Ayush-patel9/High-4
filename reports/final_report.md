# How Many Should We Stock?

Problem ID 3 · Team High-4 · November 30, 2026

[GitHub repository: github.com/Ayush-patel9/High-4](https://github.com/Ayush-patel9/High-4)

## Team members

**Table 1. Team roster.** This identifies the four project contributors and their university roll numbers for the submission.

| Name | Student ID |
| --- | --- |
| Harsh Kumar | BT2024008 |
| Ayush Patel | BT2024054 |
| Sachin Singh Nain | BT2024201 |
| Parth Malhotra | BT2024197 |

## Abstract

At the end of each day, a retailer needs to decide how much stock to have available fourteen days later. We built a pipeline that produces a sales forecast and a stocking quantity for each series and day. We compared eight model configurations and three simple baselines on two daily panels: Walmart M5 product-level sales and Favorita store-level sales by product family. The common comparison holds the predictors, training budget and evaluation rules fixed so we can judge what each model adds.

LightGBM had the lowest validation WAPE among the eight models on both panels. In the reported test periods, its WAPE was 60.38% on M5 and 14.81% on Favorita. Random Forest had the lowest continuous stocking cost among the eight on both panels. There is one designated test window per dataset. The final results come from the shared eight-model configuration, and the earlier scores recorded for the same dates are documented separately in Section 9.

## 1. Problem and outputs

For series s and target day t, output a nonnegative point forecast y_hat and a stock quantity q. The decision is made at the end of t-14. The mandatory fair cost comparator is q=y_hat. We also emit a fixed nearest-integer quantity for M5 and retain continuous quantities in Favorita's native fractional sales units. These are single-period inventory decisions; replenishment lead times, carryover, shelf life and inventory constraints are outside the observed data. Observed sales may underestimate latent demand during stockouts.

## 2. Data scope, provenance and cleaning

Both sources use daily (1D) Parquet files from AutoGluon FEV. M5 is restricted to California FOODS_3, four stores and dates from January 1, 2012. It contains 823 products, 3,292 product/store series and 4,548,856 observations. Favorita uses 632 of 1,579 store/family series, selected by the smallest SHA256(id) values, rounded to 40% of series, retaining each complete timeline. This contains 1,066,816 of 2,665,352 daily rows. Sampling series is deterministic and does not randomly divide time. We started with M5 because it provides a large, daily panel at the product and store level requested in the brief. We added Favorita to find out whether the same method could learn on a second retail panel. It measures a broader product family at each store, so each row answers a different stocking question. Selecting complete series gave us a manageable, repeatable panel and kept each series' history intact.

Source file hashes are verified before fitting. The M5 source is pinned to Hugging Face revision c1ac4ab07c90fed2da7c54d320ee9ded72a74dfe, m5/1D/train-00000-of-00001.parquet. Favorita uses favorita_stores/1D/train-00000-of-00001.parquet with checksum 67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b. M5 checksum is 69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599.

The final data guards reject duplicate series/date keys, null/nonfinite/negative labels and misaligned date/target arrays. Recorded zeros and genuine spikes are retained. M5's development audit found no missing labels or gaps inside observed series spans. Absent history remains missing, rather than becoming fabricated zero demand. Model matrices use a fixed -1 sentinel for unavailable history, with no fitted whole-dataset imputation. This sentinel is distinct from valid nonnegative sales features. PCA's imputer, scaler and PCA fit only the training sample; the common matrix already replaces unavailable history with the sentinel. Fractional Favorita sales are preserved throughout metrics. Its cost quantities are sales-unit equivalents, not indivisible SKU stock counts.

### Fitting-period exploration

**Table 2. Sales scale during fitting.** We measured the training records before judging how hard each panel would be to forecast. Compare mean and zero-sales share to see typical demand, and the 99th percentile and maximum to understand how large the busiest days can be.

| Panel | Rows | Mean sales | Zero rows | 99th percentile | Maximum |
| --- | --- | --- | --- | --- | --- |
| m5 | 3,831,588 | 2.81 | 44.82% | 31.00 | 763.00 |
| favorita | 925,248 | 375.25 | 24.99% | 5520.79 | 124717.00 |

**Table 3. Checks on the training records.** We counted data problems before fitting so incorrect labels or duplicate sales could not inflate results. A zero here means the fitting panel passed that check. Recorded days with zero sales remain valid observations.

| Panel | Invalid / missing labels | Negative labels | Duplicate keys | Series with date gaps |
| --- | --- | --- | --- | --- |
| m5 | 0 | 0 | 0 | 0 |
| favorita | 0 | 0 | 0 | 0 |

![m5 training patterns](figures/m5_eda.png)

**Figure 1. M5 training sales by weekday and month.** The weekday chart compares typical sales at the same point in the shopping week. Sunday averages 3.49 units, versus 2.39 on Wednesday, which gives the model a reason to use weekday and past weeks. The monthly chart shows how the average level changes across the fitting period. Recent and longer rolling means give the models two ways to track that level. These are observed patterns and can also reflect a changing product mix.

![favorita training patterns](figures/favorita_eda.png)

**Figure 2. Favorita training sales by weekday and month.** We used the same plots to check whether the calendar inputs made sense in a different retail panel. Sunday averages 489.93 family sales units, versus 296.15 on Thursday. The month-to-month changes suggest that one fixed series average will lose useful information. The much larger scale is consistent with a row combining an entire product family.

## 3. Column availability audit

The complete original column sets are classified below. The final comparison uses only lagged target history and deterministic calendar values. Excluded source columns are documented to prevent accidental future use.

**Table 4. Which information was available 14 days ahead.** We audited the original columns before building predictors so the model could be used at the decision date. The last column explains which fields support grouping, which become lagged inputs, and which were excluded because their future values were unavailable or unverified.

| Dataset | Original column | Type | Treatment and reason |
| --- | --- | --- | --- |
| Both | id | Static | Series identifier; grouping and eligibility only |
| Both | timestamp | Known in advance | Target date; deterministic calendar features |
| M5 | target | Outcome-like | Sales label; features use values through t-14 |
| M5 | item_id | Static | Product identity; grouping only in final comparison |
| M5 | store_id | Static | Store identity; grouping and error analysis |
| M5 | state_id | Static | Select California scope |
| M5 | dept_id | Static | Select FOODS_3 scope |
| M5 | cat_id | Static | Document food category |
| M5 | snap_CA | Known in advance | Benefit schedule; excluded from common feature set |
| M5 | snap_TX | Known in advance | Outside scope; excluded |
| M5 | snap_WI | Known in advance | Outside scope; excluded |
| M5 | sell_price | Outcome-like / ambiguous | Actual recorded price; excluded without evidence of a plan at t-14 |
| M5 | event_Cultural | Outcome-like / ambiguous | Archived event timing at cutoff unverified; excluded |
| M5 | event_National | Outcome-like / ambiguous | Archived event timing at cutoff unverified; excluded |
| M5 | event_Religious | Outcome-like / ambiguous | Archived event timing at cutoff unverified; excluded |
| M5 | event_Sporting | Outcome-like / ambiguous | Archived event timing at cutoff unverified; excluded |
| Favorita | sales | Outcome-like | Fractional target; history through t-14 only |
| Favorita | onpromotion | Outcome-like / ambiguous | Realized promotion counts; excluded without planned availability |
| Favorita | oil_price | Outcome-like | Realized economic observation; target-day value excluded |
| Favorita | holiday | Outcome-like / ambiguous | Archived holiday timing at cutoff unverified; excluded |
| Favorita | store_nbr | Static | Store grouping only |
| Favorita | family | Static | Target family identity; series grouping |
| Favorita | city | Static | Excluded from final predictors |
| Favorita | state | Static | Excluded from final predictors |
| Favorita | type | Static | Store type; excluded |
| Favorita | cluster | Static | Store cluster; excluded |

## 4. Chronological splits and eligibility

For D calendar days, the test contains round(0.10*D) days ending at the latest source date. Validation is the preceding 42 days, which gives six complete weekly cycles for a time-based comparison. Fit labels stop at validation_start-14. The 13 intervening days after the fitted cutoff are excluded from fitting but remain historical context when calculating later features. Every test row must have a valid label and at least one valid development observation for its series.

M5 has D=1,632 and n_test=163, January 9-June 19, 2016. Fit labels end November 14, 2015. Validation is November 28, 2015-January 8, 2016. Five test-only series, contributing 702 rows, are excluded; 535,781 test rows remain. Favorita has D=1,688 and n_test=169, February 28-August 15, 2017. Fit labels end January 3, 2017. Validation is January 17-February 27, 2017. All 632 selected series have fit history; all 106,808 test rows are eligible.

The fitted model is fixed during validation and test. Each day receives an as-of feature row ending at t-14. Later test-day forecasts can use earlier test observations once those observations pass the cutoff. This represents repeated daily fourteen-day-ahead decisions, not a single forecast of the entire window from its first origin. No models, scalers or PCA transformations are refitted on test rows.

## 5. Exact final predictors and leakage control

All seventeen predictors are identical across the two final panels. Calendar-date RANGE windows, partitioned by series, prevent row-position shifts across missing dates. All historical aggregation is completed before filtering output rows. Perturbation tests change future observations and verify that the prediction-date features remain unchanged.

**Table 5. The final shared predictors.** We list the exact inputs and date windows so the reader can reproduce a forecast and verify its cutoff. Short and long averages let the model respond to recent changes and stable sales levels. The observed-day count distinguishes missing history from days of zero sales.

| Predictor | Source and inclusive time range | Availability |
| --- | --- | --- |
| sales_lag_14d | Sales at t-14 | Latest permitted observation |
| sales_lag_21d | Sales at t-21 | At least 14 days old |
| sales_lag_28d | Sales at t-28 | At least 14 days old |
| sales_lag_42d | Sales at t-42 | At least 14 days old |
| sales_lag_56d | Sales at t-56 | At least 14 days old |
| sales_lag_364d | Sales at t-364 | Previous-year same weekday |
| sales_mean_7d | Mean sales, t-20 through t-14 | Ends at cutoff |
| sales_mean_28d | Mean sales, t-41 through t-14 | Ends at cutoff |
| sales_mean_56d | Mean sales, t-69 through t-14 | Ends at cutoff |
| sales_std_28d | Population standard deviation, t-41 through t-14 | Ends at cutoff |
| sales_nonzero_rate_28d | Fraction positive, t-41 through t-14 | Ends at cutoff |
| sales_observed_days_28d | Observation count, t-41 through t-14 | Ends at cutoff; identifies incomplete history |
| day_of_week | ISO weekday of t, 1-7 | Calendar known ahead |
| month | Calendar month of t | Calendar known ahead |
| day_of_month | Day of month of t | Calendar known ahead |
| day_of_year | Day of year of t | Calendar known ahead |
| iso_week_of_year | ISO week of t | Calendar known ahead |

We used weekday-aligned lags to capture recurring shopping patterns. Short means react to recent changes, longer means smooth noisy days, and the annual lag gives the model the corresponding weekday 52 weeks earlier. The standard deviation and share of nonzero days describe stability and intermittency. The observed-day count helps distinguish missing history from sparse sales. The deterministic calendar adds weekly and seasonal context without requiring future sales or a promotion schedule.

The earlier M5 reference used these 17 predictors plus an annual 15-day mean and three deterministic holiday flags. We used the shared 17 for the final comparison so both datasets receive the same inputs without importing M5-specific US holidays into the Ecuador panel. The archive describes the earlier feature selection and ensemble results.

## 6. Models and fitting budget

All eight final models see the same seeded 250,000-row sample of permitted training labels per dataset, ordered by series/date before seeded selection. Sampling and settings are fixed across datasets. This budget makes the classical models feasible, but does not measure each family's maximum possible accuracy. Predictions are clipped at zero. Trees use numeric calendar inputs consistently; the native M5 reference has its own categorical calendar treatment. Training sample WAPE is in-sample on the fitted subset, not the full training partition.

**Table 6. The eight model configurations.** We compared a linear approach, individual and averaged trees, and several kinds of boosting on the same fitting records. Read the second column to see the purpose and settings of each configuration. This design limits differences in the comparison to model choices under a common data budget.

| Model | Fixed configuration and motivation |
| --- | --- |
| PCA + Ridge | Scale predictors; retain 95% explained variance with full-SVD PCA; Ridge alpha 10. Tests a compact linear representation; PCA alone cannot predict sales. |
| Decision Tree | Depth 18, minimum leaf 100, max features 0.85. A nonlinear single-tree comparison. |
| Random Forest | 60 trees, depth 18, minimum leaf 60, max features 0.75, max samples 0.8. Bagging trades larger artifacts for reduced variance. |
| AdaBoost | 35 depth-4 trees, minimum leaf 100, learning rate 0.05, linear loss. Reweights difficult regression observations. |
| Gradient Boosting | 60 trees, Huber loss, depth 3, minimum leaf 100, learning rate 0.05, subsample/max features 0.8. Sequentially models residual structure. |
| Histogram Gradient Boosting | Absolute-error loss, 120 iterations, 31 leaves, minimum leaf 100, L2 2, early stopping disabled. Efficient histogram-based comparison. |
| XGBoost | Tests an alternative regularized boosting implementation. Absolute-error objective, 180 trees, depth 7, learning rate 0.05, minimum child weight 100, row/column sampling 0.8, L2 2, histogram tree method. |
| LightGBM L1 | Uses leaf-wise boosting with an objective that targets the WAPE numerator. Absolute-error objective, 220 rounds, 31 leaves, learning rate 0.05, minimum leaf 250, L2 2, deterministic column-wise fitting. |

The seasonal naive predicts sales from the same weekday two weeks earlier. The 28-day moving average smooths the latest four weeks available at the cutoff (t-41 through t-14). Both use the product or family's fitted series average when the required history is absent. The series average is also a baseline in its own right. Together, they tell us whether the extra complexity beats weekly repetition, short-term smoothing, and a long-run level.

All random seeds are 42. Numerical library versions, source/model/sample hashes and timings are included in final_comparison.json. The full-data M5 reference and earlier ensemble configurations are preserved separately, with different budgets and objectives clearly identified.

### Boosting models covered

The comparison includes AdaBoost, conventional Gradient Boosting, Histogram Gradient Boosting, XGBoost and LightGBM. These span reweighting, residual fitting and tree boosting with histogram-based training. CatBoost was outside this comparison. The supplied problem brief defines the forecasting task and metrics, and does not list required algorithms.

### Holiday features and December 25

Deterministic target-date holidays are permitted by the fourteen-day rule. Excluding them from the final common 17-feature recipe was a simplification for a uniform generic calendar representation across datasets, not a leakage requirement. That choice sacrifices useful knowledge, particularly the M5 Christmas closure pattern. The earlier M5-specific 21-feature reference does include deterministic holiday indicators. Its result is kept separate because features, fitting budget and categorical treatment differ, so that comparison cannot isolate a causal holiday-feature effect.

M5 observed validation sales total only six units on December 25, 2015. This is consistent with the known Christmas closure pattern; the panel itself supplies no explicit store-closure indicator, so closure is contextual interpretation rather than a directly observed label. Generic weekday/month features cannot identify that exceptional date reliably. The final common recipe can consequently overforecast the closed day even while underforecasting most other days. We preserve this limitation rather than adding holiday predictors after inspecting the test results. A separate development comparison with and without local holidays would help isolate their contribution.

## 7. Metrics and stock policy

WAPE = sum(abs(y-y_hat))/sum(y), calculated across eligible series/day rows. It is not an average of per-series percentages and not one minus classification accuracy. MAE is the numerator divided by row count. A zero-sales group keeps its error totals but has undefined WAPE, displayed as a dash. Aggregate daily plots sum predictions for readability; their cancellation does not change the primary row-level metric.

Shortage = sum(max(y-q,0)); excess = sum(max(q-y,0)). NSC = (2*shortage+excess)/sum(y), with shortage cost 2 and excess cost 1. The complete supplied two-page brief was checked, including its final metrics section; it ends after naming WAPE and NSC and contains no formula or cost weights. These weights and observed-sales normalization are therefore explicit project assumptions, not a recovered assignment definition. They are not a universal mandated definition. NSC is nonnegative, can exceed one, and is not an accuracy percentage. Under the assumed one-period cost the optimal conditional quantile is 2/(2+1)=2/3, not an NSC target of 2/3.

Every final model reports continuous q=y_hat. M5 also reports fixed nearest-integer q=floor(max(y_hat,0)+0.5); no margin or rounding is selected using test scores. Favorita reports continuous quantities because sales include fractional units and the target aggregates families. The earlier M5 quantile and safety-margin policies were calibrated on development windows only and remain distinct experiments. They cannot be transferred to another model's predictions without development calibration.

## 8. Three systematic analyses

Data and prediction visualization compares daily actual/predicted totals, sales-zero frequency, mean demand and ten forecast calibration bins for every model on both validation and test. The plots reveal trend mismatch and calibration while the report preserves series/day error. Calibration compares mean forecast with mean actual sales in equally sized bins sorted by forecasts. It helps detect bias at different forecast levels.

Efficiency analysis records fit seconds, prediction seconds and serialized model bytes for all eight models on the same matrix within each dataset. Timings are single-run wall-clock measurements on a shared desktop workload, rather than repeated isolated performance trials, and predictions include both validation/test workloads separately. Fit time is counted once; it is not summed across partitions. The accuracy/compute trade-off should be assessed within each dataset and sample budget.

Error analysis groups forecasts by store, training-volume tercile and training zero-sales frequency. Every group reports actual sales, absolute error, error share, WAPE and bias. Cohorts are fitted from training history only. Group percentages with tiny actual-sales denominators can be large while contributing little to total error. Store and volume/sparsity segments are reconciled against the ungrouped totals in automated checks.

## 9. Evaluation history and limitations

The team kept one chronological test window per dataset. The final comparison uses a fixed set of models and quantities, with no test-based search for features, settings or stock margins. The repository records a separate score for the saved 21-feature M5 reference on the same M5 dates, and two 21-feature Favorita comparisons on the same Favorita dates. The final 17-feature results come from the common comparison. Checking the saved forecasts and metrics afterward is verification of that run. Because the earlier scores were available, we use the final scores to compare the fixed models on those dates and describe the run history instead of calling them a fresh blind test. [Evaluation history and source links](https://github.com/Ayush-patel9/High-4/blob/main/docs/evaluation-history.md)

One shared-development experiment had mistakenly removed gap rows before calculating window features. Its results are explicitly superseded and excluded from the authoritative dashboard. The corrected final computation retains full historical context before selecting fit/score rows. Windows CRLF model loading and fractional metric-denominator issues were also corrected and tested. Old experiment reports carry a historical status notice; their original holdout flags describe the scope of that experiment, not the project's current global state.

Additional limitations include observed-sales censoring by unobserved stockouts, no verified future promotion/price plans, different target aggregation across datasets, a sampled model-family fitting budget, no causal claim about feature importance, limited seasonal validation, and no inventory carryover simulation. Training versus test WAPE also reflects different sales distributions. Lower Favorita error supports a working recipe but does not establish an irreducible M5 error floor.

## 10. Interface and reproducibility

The static dashboard loads aggregates exported from the same machine-readable report used for these tables. It offers dataset, partition, model and error-group selection, all-model scores, cost comparisons, fit/model-size measurements, prediction plots, calibration tables and CSV downloads. An experiment catalog links earlier feature, reference, ensemble and transfer results; the original M5 diagnostics remain available as a historical view. No hand-entered dashboard scores are maintained.

We provide the final test forecasts and stock quantities as a compressed Parquet archive. Every eligible series and day has a target, a forecast cutoff, eight forecast columns and eight operational quantity columns. The source Parquet files and intermediate validation predictions are generated locally. Published model archives contain eight fitted models per dataset. Their hashes and runtime versions help the reader identify the exact run behind the report.

The independent verification recomputed WAPE and both forms of NSC from saved forecasts for 32 model/partition pairs and checked 16 model artifacts. It also verified that the saved cutoffs equal the target date minus 14 days. Start with the repository README to reproduce the feature and fitting pipeline or open the dashboard with its bundled results.


## 11. Final common-protocol measured results

Training WAPE uses the 250,000 fitted rows. Validation and test score every eligible row. Val. and Test NSC use q = y_hat, and Op. Test NSC uses the documented operational quantity rule. Full-training reference results are documented in the archive.

### Walmart M5

Training-fitted PCA retains 10 of 17 components, explaining 96.04% of the standardized training variance. This criterion is unsupervised and does not guarantee improved forecast accuracy.

**Table 7. Walmart M5 accuracy and stocking cost.** We show training, validation and test error together to distinguish fitted performance from performance on later dates. Compare the cost columns separately. The model that predicts sales most accurately can still leave expensive shortages.

| Model | Train WAPE | Val. WAPE | Test WAPE | Val. NSC | Test NSC | Op. Test NSC |
| --- | --- | --- | --- | --- | --- | --- |
| PCA + Ridge | 66.07% | 76.25% | 65.34% | 1.0992 | 0.9811 | 0.9699 |
| Decision Tree | 64.07% | 76.12% | 65.07% | 1.1099 | 0.9921 | 0.9773 |
| Random Forest | 62.79% | 74.45% | 63.35% | 1.0837 | 0.9646 | 0.9475 |
| AdaBoost | 69.71% | 82.80% | 68.39% | 1.1668 | 1.0362 | 1.0276 |
| Gradient Boosting | 65.01% | 72.94% | 64.31% | 1.1182 | 1.0422 | 1.0231 |
| Histogram Gradient Boosting | 60.40% | 66.47% | 60.40% | 1.0974 | 1.0274 | 1.0237 |
| XGBoost | 61.77% | 68.32% | 61.85% | 1.0984 | 1.0193 | 1.0039 |
| LightGBM L1 | 60.44% | 66.15% | 60.38% | 1.0904 | 1.0248 | 1.0241 |

**Table 8. Walmart M5 stock errors and computing effort.** We break the stocking result into units short and units left over so the reader can see which matters under the 2:1 cost rule. The time and file-size columns show what each model cost to fit, run and store in this experiment.

| Model | Test shortage | Test excess | Fit seconds | Test predict seconds | Model MiB |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | 434,117.23 | 431,636.79 | 0.65 | 0.13 | 0.003 |
| Decision Tree | 452,454.10 | 409,641.38 | 2.00 | 0.06 | 0.176 |
| Random Forest | 438,678.07 | 400,640.21 | 14.42 | 0.89 | 9.855 |
| AdaBoost | 466,750.41 | 439,377.04 | 27.57 | 0.97 | 0.069 |
| Gradient Boosting | 528,816.26 | 323,269.93 | 19.01 | 0.30 | 0.083 |
| Histogram Gradient Boosting | 561,040.75 | 239,199.54 | 4.66 | 11.09 | 0.427 |
| XGBoost | 531,039.06 | 288,515.81 | 16.66 | 3.21 | 0.802 |
| LightGBM L1 | 557,837.34 | 242,201.95 | 11.59 | 7.37 | 0.636 |

The preceding shortage/excess totals use continuous q=y_hat. The following operational totals use the fixed quantity rule, nearest integer for M5 and continuous native sales units for Favorita. No test-based cost calibration is applied.

**Table 9. Walmart M5 quantities under the fixed stocking rule.** We score the quantities used for stocking separately from the continuous forecasts. Rounding to whole units can change which model produces the lowest cost. Use total cost for the measured volume and normalized cost for comparison across rules.

| Model | Operational shortage | Operational excess | Operational cost | Operational NSC |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 429,058.00 | 426,951.00 | 1,285,067.00 | 0.9699 |
| Decision Tree | 449,534.00 | 395,785.00 | 1,294,853.00 | 0.9773 |
| Random Forest | 431,442.00 | 392,584.00 | 1,255,468.00 | 0.9475 |
| AdaBoost | 450,626.00 | 460,304.00 | 1,361,556.00 | 1.0276 |
| Gradient Boosting | 523,153.00 | 309,257.00 | 1,355,563.00 | 1.0231 |
| Histogram Gradient Boosting | 559,777.00 | 236,817.00 | 1,356,371.00 | 1.0237 |
| XGBoost | 529,347.00 | 271,405.00 | 1,330,099.00 | 1.0039 |
| LightGBM L1 | 559,906.00 | 237,124.00 | 1,356,936.00 | 1.0241 |

**Table 10. Walmart M5 simple benchmarks.** We tested rules a store could apply without fitting a machine-learning model. Compare these scores with the fitted models on the same dates to see whether extra complexity helps accuracy, stock cost, or both.

| Baseline | Validation WAPE | Test WAPE | Test NSC |
| --- | --- | --- | --- |
| moving average | 74.60% | 65.14% | 1.0008 |
| seasonal naive | 86.75% | 75.77% | 1.1461 |
| series average | 101.97% | 76.77% | 1.1315 |

The lowest validation WAPE is from LightGBM L1; lowest validation continuous NSC is from Random Forest. The observed lowest test WAPE is LightGBM L1. These descriptive rankings are not test-informed tuning. For the validation-leading model, test WAPE is 60.38%, mean sales 2.47 and zero-sales fraction 42.35%.

![m5 comparison](figures/m5_comparison.png)

**Figure 3. M5 accuracy and fitting time.** The bars show each model's validation and test WAPE. The scatter shows what a lower test error cost in fit time on this run. LightGBM recorded 60.38% test WAPE at 11.59 seconds. Histogram Gradient Boosting was within 0.02 percentage points at 4.66 seconds, although its test prediction time was longer. The two are effectively close on forecast error here. Random Forest gives up some WAPE and lowers stocking cost.

![m5 daily totals](figures/m5_predictions.png)

**Figure 4. M5 daily totals for the validation-leading model.** Adding up the day's series helps readers spot broad swings and sustained underforecasting. On the largest observed test day, March 26, 2016, sales were 11,647 units and LightGBM forecast about 7,406. It underforecast total test sales by 23.82%. The figure helps explain the high shortage cost. WAPE still measures each product and store separately.

**Table 11. Walmart M5 error for low- and high-volume series.** We split series using their average sales in training to see where forecast difficulty changes with volume. The error-share column shows whether the low-volume group accounts for much of the total miss even when its WAPE looks large.

| Model | Low-volume test WAPE | High-volume test WAPE | Low-volume error share |
| --- | --- | --- | --- |
| PCA + Ridge | 124.02% | 52.96% | 16.26% |
| Decision Tree | 115.40% | 54.16% | 15.19% |
| Random Forest | 114.25% | 52.31% | 15.45% |
| AdaBoost | 136.45% | 55.60% | 17.09% |
| Gradient Boosting | 115.96% | 53.60% | 15.45% |
| Histogram Gradient Boosting | 94.27% | 51.77% | 13.37% |
| XGBoost | 105.35% | 52.11% | 14.59% |
| LightGBM L1 | 94.49% | 51.76% | 13.41% |

For LightGBM L1, the highest store WAPE occurs at store CA_4 (72.60%), contributing 16.71% of total absolute error. PCA + Ridge fits fastest; Random Forest has the largest serialized artifact. Full per-model store, volume, sparsity, calibration and date summaries are in the dashboard and machine-readable report.

#### Comparisons with simple baselines

On validation, moving average has WAPE 74.60% and continuous NSC 1.0880. It beats PCA + Ridge, Decision Tree, AdaBoost on WAPE, and PCA + Ridge, Decision Tree, AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, LightGBM L1 on NSC.

On validation, seasonal naive has WAPE 86.75% and continuous NSC 1.2943. It beats none of the fitted models on WAPE, and none of the fitted models on NSC.

On test, moving average has WAPE 65.14% and continuous NSC 1.0008. It beats PCA + Ridge, AdaBoost on WAPE, and AdaBoost, Gradient Boosting, Histogram Gradient Boosting, XGBoost, LightGBM L1 on NSC.

On test, seasonal naive has WAPE 75.77% and continuous NSC 1.1461. It beats none of the fitted models on WAPE, and none of the fitted models on NSC.

The moving average therefore outperforms PCA + Ridge and AdaBoost on test WAPE. Decision Tree is only marginally better than that baseline, so its complexity brings little measured accuracy benefit in this run. LightGBM improves forecast WAPE but its continuous stock cost is worse than the moving average, reinforcing that forecasting and stocking are different objectives.

### Favorita, fixed 40% series scope

Training-fitted PCA retains 7 of 17 components, explaining 95.45% of the standardized training variance. This criterion is unsupervised and does not guarantee improved forecast accuracy.

**Table 12. Favorita accuracy and stocking cost.** We show training, validation and test error together to distinguish fitted performance from performance on later dates. Compare the cost columns separately. The model that predicts sales most accurately can still leave expensive shortages.

| Model | Train WAPE | Val. WAPE | Test WAPE | Val. NSC | Test NSC | Op. Test NSC |
| --- | --- | --- | --- | --- | --- | --- |
| PCA + Ridge | 26.40% | 21.79% | 17.71% | 0.2788 | 0.2422 | 0.2422 |
| Decision Tree | 21.33% | 16.93% | 16.74% | 0.2317 | 0.2430 | 0.2430 |
| Random Forest | 19.72% | 15.45% | 15.06% | 0.2099 | 0.2197 | 0.2197 |
| AdaBoost | 30.29% | 24.77% | 23.43% | 0.3283 | 0.3339 | 0.3339 |
| Gradient Boosting | 24.36% | 21.57% | 20.07% | 0.3769 | 0.3580 | 0.3580 |
| Histogram Gradient Boosting | 20.08% | 16.00% | 15.63% | 0.2448 | 0.2447 | 0.2447 |
| XGBoost | 21.60% | 18.79% | 18.61% | 0.3155 | 0.3194 | 0.3194 |
| LightGBM L1 | 19.68% | 15.38% | 14.81% | 0.2313 | 0.2306 | 0.2306 |

**Table 13. Favorita stock errors and computing effort.** We break the stocking result into units short and units left over so the reader can see which matters under the 2:1 cost rule. The time and file-size columns show what each model cost to fit, run and store in this experiment.

| Model | Test shortage | Test excess | Fit seconds | Test predict seconds | Model MiB |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | 3,635,200.19 | 6,252,066.88 | 1.21 | 0.07 | 0.003 |
| Decision Tree | 4,218,630.22 | 5,130,428.71 | 5.32 | 0.03 | 0.173 |
| Random Forest | 3,859,864.78 | 4,549,252.72 | 133.84 | 0.71 | 9.215 |
| AdaBoost | 5,559,996.81 | 7,523,376.67 | 75.71 | 0.81 | 0.082 |
| Gradient Boosting | 8,778,958.13 | 2,431,311.68 | 70.75 | 0.13 | 0.083 |
| Histogram Gradient Boosting | 4,934,443.27 | 3,794,350.77 | 13.00 | 2.60 | 0.429 |
| XGBoost | 7,442,522.42 | 2,952,512.22 | 18.11 | 0.71 | 0.695 |
| LightGBM L1 | 4,610,865.63 | 3,657,818.54 | 14.97 | 2.08 | 0.636 |

The preceding shortage/excess totals use continuous q=y_hat. The following operational totals use the fixed quantity rule, nearest integer for M5 and continuous native sales units for Favorita. No test-based cost calibration is applied.

**Table 14. Favorita quantities under the fixed stocking rule.** We score the quantities used for stocking separately from the continuous forecasts. Family sales allow fractions, so the fixed quantity rule preserves the continuous forecast. Use total cost for the measured volume and normalized cost for comparison across rules.

| Model | Operational shortage | Operational excess | Operational cost | Operational NSC |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 3,635,200.19 | 6,252,066.88 | 13,522,467.27 | 0.2422 |
| Decision Tree | 4,218,630.22 | 5,130,428.71 | 13,567,689.15 | 0.2430 |
| Random Forest | 3,859,864.78 | 4,549,252.72 | 12,268,982.28 | 0.2197 |
| AdaBoost | 5,559,996.81 | 7,523,376.67 | 18,643,370.28 | 0.3339 |
| Gradient Boosting | 8,778,958.13 | 2,431,311.68 | 19,989,227.93 | 0.3580 |
| Histogram Gradient Boosting | 4,934,443.27 | 3,794,350.77 | 13,663,237.32 | 0.2447 |
| XGBoost | 7,442,522.42 | 2,952,512.22 | 17,837,557.07 | 0.3194 |
| LightGBM L1 | 4,610,865.63 | 3,657,818.54 | 12,879,549.80 | 0.2306 |

**Table 15. Favorita simple benchmarks.** We tested rules a store could apply without fitting a machine-learning model. Compare these scores with the fitted models on the same dates to see whether extra complexity helps accuracy, stock cost, or both.

| Baseline | Validation WAPE | Test WAPE | Test NSC |
| --- | --- | --- | --- |
| moving average | 26.87% | 23.95% | 0.3589 |
| seasonal naive | 18.08% | 19.11% | 0.2873 |
| series average | 33.35% | 34.45% | 0.6579 |

The lowest validation WAPE is from LightGBM L1; lowest validation continuous NSC is from Random Forest. The observed lowest test WAPE is LightGBM L1. These descriptive rankings are not test-informed tuning. For the validation-leading model, test WAPE is 14.81%, mean sales 522.83 and zero-sales fraction 7.45%.

![favorita comparison](figures/favorita_comparison.png)

**Figure 5. Favorita accuracy and fitting time.** The bars show that LightGBM and Random Forest were close in validation WAPE. The scatter shows a wider difference in fitting time: 14.97 seconds for LightGBM and 133.84 seconds for Random Forest. Forest had the lower stocking cost. When compute or forecast accuracy matters, LightGBM is the better fit in this comparison. When shortage is weighted twice as much as excess, the forest's different quantity balance matters.

![favorita daily totals](figures/favorita_predictions.png)

**Figure 6. Favorita daily totals for the validation-leading model.** The line chart shows whether the model follows the scale of daily sales and where peaks escape it. On the largest observed test day, April 1, 2017, actual sales were about 562,706 family sales units and LightGBM forecast about 438,521. Across test, the net bias was only -1.71%, so a small overall bias can still hide a large shortfall on a peak day.

**Table 16. Favorita error for low- and high-volume series.** We split series using their average sales in training to see where forecast difficulty changes with volume. The error-share column shows whether the low-volume group accounts for much of the total miss even when its WAPE looks large.

| Model | Low-volume test WAPE | High-volume test WAPE | Low-volume error share |
| --- | --- | --- | --- |
| PCA + Ridge | 232.99% | 15.97% | 4.83% |
| Decision Tree | 132.91% | 15.68% | 2.91% |
| Random Forest | 117.10% | 13.98% | 2.85% |
| AdaBoost | 327.43% | 19.27% | 5.13% |
| Gradient Boosting | 85.84% | 19.60% | 1.57% |
| Histogram Gradient Boosting | 53.76% | 15.02% | 1.26% |
| XGBoost | 57.63% | 18.23% | 1.14% |
| LightGBM L1 | 53.62% | 14.19% | 1.33% |

For LightGBM L1, the highest store WAPE occurs at store 32.0 (44.95%), contributing 1.08% of total absolute error. PCA + Ridge fits fastest; Random Forest has the largest serialized artifact. Full per-model store, volume, sparsity, calibration and date summaries are in the dashboard and machine-readable report.

#### Comparisons with simple baselines

On validation, moving average has WAPE 26.87% and continuous NSC 0.3618. It beats none of the fitted models on WAPE, and Gradient Boosting on NSC.

On validation, seasonal naive has WAPE 18.08% and continuous NSC 0.2457. It beats PCA + Ridge, AdaBoost, Gradient Boosting, XGBoost on WAPE, and PCA + Ridge, AdaBoost, Gradient Boosting, XGBoost on NSC.

On test, moving average has WAPE 23.95% and continuous NSC 0.3589. It beats none of the fitted models on WAPE, and none of the fitted models on NSC.

On test, seasonal naive has WAPE 19.11% and continuous NSC 0.2873. It beats AdaBoost, Gradient Boosting on WAPE, and AdaBoost, Gradient Boosting, XGBoost on NSC.

Seasonal naive outperforms AdaBoost and Gradient Boosting on test WAPE and also beats XGBoost on continuous NSC. Its validation WAPE also beats XGBoost. Favorita AdaBoost's low-volume test WAPE is 327.43%: absolute error 670,673.06 divided by actual sales 204,829.66. Mean forecast is 23.47, versus mean observed sales 5.74; bias is +308.54%. Thus this is substantial overforecasting amplified by a small denominator, not merely an innocuous percentage artifact. This group contributes 5.13% of AdaBoost's total error. A shared weak-learner/reweighting recipe can struggle across highly heterogeneous target scales, but this run does not isolate a causal mechanism.

## 12. Why M5 forecasts miss

We checked the suggestion that the same product at the same store often repeats its sales. The check covers 138,054 development validation rows and uses the closest same weekday available when the forecast is made, 14 days before the target. A positive sale on that earlier day was followed by a positive sale on 67.1% of rows, compared with 30.8% after a zero. This is useful evidence about whether anything will sell. The exact unit count repeated on 43.4% of all rows, and 83.2% of those matches were two zero-sales days. Among target days with a sale, only 15.1% sold exactly the earlier quantity.

![Probability of a positive sale by lag-14 sales and the share of errors by actual units](figures/m5_repetition.png)

**Figure 7. Recurrence and error concentration on M5 validation.** The left panel shows why two-week-old sales are worth including as an input. The right panel shows where that signal leaves room for error. Days with at least ten units sold made up 4.0% of rows but accounted for 26.6% of the reference model's absolute error. About 89.9% of the error in this group came from forecasts below actual sales. Conversely, zero-sales days accounted for 20.1% of error despite covering 51.9% of rows. Focusing only on zero sales would miss most of the error.

Simply copying sales from 14 days earlier scored 86.75% WAPE. Averaging the most recent 28 available days reduced it to 74.60%, and the frozen full-training LightGBM reference reduced it to 64.64%. Its average miss was 1.25 units per row against average sales of 1.94. Smoothing helped with noisy daily counts, and combining several windows with calendar inputs improved on smoothing alone. The model still underforecast total units by 20.6%. We can measure that shortfall, including its concentration on busy days. Without verified stock or promotion plans, we cannot tell which spikes came from promotions, stock availability or other events. [Repetition audit and reproduction steps](https://github.com/Ayush-patel9/High-4/blob/main/reports/m5_repetition.md)


### Objective functions, underforecasting and inventory cost

M5 LightGBM's total forecast bias is -23.82%, consistent with daily curves sitting substantially below observed totals. Shortage is 557,837.34 versus excess 242,201.95. LightGBM, XGBoost and Histogram Gradient Boosting minimize absolute-error objectives here, which target a conditional median in the ideal population setting. On skewed, zero-heavy demand a median can be below the mean, so good absolute-error accuracy can coexist with net underforecasting. This objective-based explanation is consistent with the evidence, not a controlled causal comparison.

Decision Tree and Random Forest use squared-error criteria and mean-valued leaves; conventional Gradient Boosting uses Huber loss, whose solution balances quadratic and linear residual penalties. AdaBoost.R2 uses its configured linear loss in example reweighting and a weighted-median ensemble prediction; it is not equivalent to fitting the same global L1 objective as LightGBM. PCA + Ridge fits penalized squared error. Architectures, regularization, sampling and capacity also differ, so loss alone cannot explain every ranking. Random Forest has lower continuous NSC than the WAPE-leading LightGBM on both final test panels under the chosen 2:1 costs.

The one-period newsvendor optimum under those weights is the conditional 2/3 demand quantile. None of the final common-recipe point models explicitly trains to that quantile; nearest rounding does not make an L1 point model cost-optimal. The earlier reference-only quantile calibration is a separate development experiment. Consequently the final stock results benchmark fixed decisions and do not establish optimal stocking cost.

## 13. Conclusion

The 14-day history contains useful forecasting signal in both retail panels. Under the common recipe, LightGBM led the eight models on validation WAPE. Its reported M5 test WAPE was 60.38%, versus 65.14% for the 28-day moving average. On Favorita it scored 14.81%, versus 19.11% for seasonal naive, the stronger simple baseline there. These comparisons improve on the baselines within each dataset. The sales targets differ in granularity, so the two percentages answer different questions.

The forecast and the stock decision should be assessed separately. On M5, Random Forest's continuous NSC of 0.9646 beat LightGBM's 1.0248 despite higher WAPE. On Favorita the same comparison was 0.2197 versus 0.2306. The doubled shortage cost favors a different balance of errors. Our whole-unit policy for M5 tests a fixed rounding rule and keeps the continuous comparator visible. A retailer would first confirm the cost weights and evaluate any tuned policy on a new future window.

The results compare fixed models on the dates listed in Section 4. A new future window would show how well the results transfer to a different season. Our targets are recorded sales. Without stock status, we cannot infer how much customers would have bought if all shelves had been full.

## Links and references

- [High-4 GitHub repository and reproduction commands](https://github.com/Ayush-patel9/High-4)
- [Assignment brief](https://github.com/Ayush-patel9/High-4/blob/main/Topic3_Retail_Stock_Planning.pdf)
- [Dashboard files and run instructions](https://github.com/Ayush-patel9/High-4#run-the-interface)
- [Machine-readable comparison](https://github.com/Ayush-patel9/High-4/blob/main/reports/final_comparison.json) · [Independent verification](https://github.com/Ayush-patel9/High-4/blob/main/reports/result_verification.json)
- [Forecast and stock quantity archive and schema](https://github.com/Ayush-patel9/High-4/tree/main/results) · [Fitted model archives](https://github.com/Ayush-patel9/High-4/tree/main/models/final)
- [Figure gallery](https://github.com/Ayush-patel9/High-4/blob/main/reports/figures/README.md) · [Evaluation history](https://github.com/Ayush-patel9/High-4/blob/main/docs/evaluation-history.md)
- [All earlier experiment configurations and evidence](https://github.com/Ayush-patel9/High-4/blob/main/reports/experiments.md)
- [AutoGluon FEV source collection](https://huggingface.co/datasets/autogluon/fev_datasets) · [M5 organizer resources](https://github.com/Mcompetitions/M5-methods)
- [WAPE interpretation](https://robjhyndman.com/hyndsight/wape.html) · [Stocking cost and the newsvendor quantile](https://ocw.mit.edu/courses/15-772j-d-lab-supply-chains-fall-2014/6952be57b43aa185119c6f114908bcc5_MIT15_772JF14_Newsboy.pdf)

## Archive. How the original M5 experiment evolved

### Why we started with M5

We picked the California FOODS_3 subset because it matches the brief's individual product and store decision and gives us 4.55 million daily records. We first built a clean baseline we could explain. The 28-day moving average uses sales through t-14 and forecast 2.06 units per product and store per day on the latest 42-day development block. Actual sales averaged 1.94 units. Its WAPE was 74.60%, based on the absolute error of each product/store/day forecast. Matching the overall average alone can hide large errors on individual rows.

### What improved and what did not

**Table 17. How the earlier M5 experiments changed.** We kept the same late validation dates so we could see which changes helped on a holiday-heavy block. The last column records the reason for each trial and its tradeoff. Round 3 lowered forecast error, while Round 1 had the lower stocking cost.

| Earlier experiment | Latest M5 validation WAPE | What we learned |
| --- | --- | --- |
| 28-day moving average | 74.60% | Four weeks of history give a simple benchmark for noisy daily sales. |
| Gradient Boosting, 250k rows and 21 predictors | 72.87% | Nonlinear residual modelling improved on the moving average, but other boosting configurations gave larger gains. |
| Full-training LightGBM reference | 64.64% | The frozen 21-feature model used 3.83 million fitting rows and an absolute-error objective aligned with WAPE. |
| Round 1 blend | 63.73% | Volume-specific weights combined models with different biases. Its provisional NSC, 1.0667, was best among the three rounds and the reference under q = y_hat. |
| Round 2 blend | 65.04% | Extra weekly, annual and cross-store history helped earlier folds but missed the holiday-heavy latest block. |
| Round 3 blend | 63.41% | We combined regularized models and added three earlier seasonal folds. Pooled WAPE improved from 64.00% to 62.93%, with gains in all six folds. |

The project also tried Random Forest variants, cross-store history and per-store specialists. None improved on the full-training reference on the latest development block. Cross-store history narrowly missed its predefined earlier-fold improvement threshold. The specialist blend improved its earlier folds but scored 64.76% on the latest block. We kept the global model as the reference because the late-period results did not justify replacing it with those variants. Round 3 improved latest WAPE by 11.19 percentage points over the moving average, but it underforecast total sales by 24.3%. Its NSC of 1.0729 was slightly above the reference's 1.0724. Forecast error and stock cost led to different choices. [Ensemble results](https://github.com/Ayush-patel9/High-4/blob/main/reports/m5_ensemble_results.md) · [M5-only model comparison](https://github.com/Ayush-patel9/High-4/blob/main/reports/m5_model_comparison.md)

### Why the error stayed high

Section 12 shows where the original model missed. Sales often repeated as an event, but the quantity was much less stable. High-sales days were disproportionately costly to miss. The 14-day cutoff gives the model older evidence, and the available data do not establish which shortfalls were driven by prices, promotions or stockouts. [Forecast accuracy audit](https://github.com/Ayush-patel9/High-4/blob/main/reports/forecast_accuracy_analysis.md)

### Why we stopped treating the M5-only recipe as the final comparison

M5 stayed in the submission. We archived its specialized 21-feature and ensemble runs because we wanted to compare the same eight models and inputs on two different retail problems. Favorita was a check that the method could learn outside M5. Its larger store-family totals and fewer zero-sales rows make its WAPE a different measurement problem. The smaller percentage does not establish a better model at the SKU level.

### What the stock policy experiment changed

The first policy trials rounded both the safety margin and the quantile forecast upward. That reduced shortage but added excess on sparse days because a small positive quantity became one unit. The team compared scaling and rounding on two earlier development windows. The nearest-integer quantile policy reached 1.01246 NSC on the latest block, versus 1.13332 for upward rounding and 1.07245 for the continuous point forecast. This illustrates why the quantity rule matters after fitting, and why a policy calibrated for one model should not automatically be applied to another. The shared two-dataset tables use the fixed policies described in Section 7. [Historical policy audit](https://github.com/Ayush-patel9/High-4/blob/main/reports/forecast_accuracy_analysis.md)

The earlier frozen M5 LightGBM was evaluated separately at 60.06% test WAPE. Round 3's 63.41% is a development result. Its richer feature recipe and six-fold selection distinguish it from the final shared LightGBM, and the later folds were added after seeing earlier development results. Round 3 has no final test score. Keeping these runs separate makes it possible to explain the project history without implying that any one result meets all three goals of lower forecast error, lower stock cost and a fresh holdout result. [Fixed-reference evaluation](https://github.com/Ayush-patel9/High-4/blob/main/reports/m5_reference_split_evaluation.md) · [Favorita transfer check](https://github.com/Ayush-patel9/High-4/blob/main/reports/retail_transfer_check.md)

## Appendix A. Complete per-model prediction, calibration and error analysis

All eight final model families appear for both datasets and both scored partitions. Store and sparsity tables show row-level WAPE, not the error of aggregated forecasts. Cohorts come from fitting history. Abbreviations: PCA = PCA + Ridge; DT = Decision Tree; RF = Random Forest; ADA = AdaBoost; GB = Gradient Boosting; HGB = Histogram Gradient Boosting; XGB = XGBoost; LGB = LightGBM L1. Calibration bins are equal-count forecast ranks; comparisons of their means are descriptive, not a fitted recalibration.

### M5 - validation

![Walmart M5 validation daily predictions](figures/m5_validation_all_models_1.png)

**Figure A1. Walmart M5 validation, group 1.** Plotting these models on the same dates shows how they respond to daily peaks. On 2015-12-06, the highest recorded day in this validation window, 1 of the 4 models forecast less than the 8,642 units recorded. Random Forest was closest on that day at 8,743 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

![Walmart M5 validation daily predictions](figures/m5_validation_all_models_2.png)

**Figure A2. Walmart M5 validation, group 2.** Plotting these models on the same dates shows how they respond to daily peaks. On 2015-12-06, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 8,642 units recorded. XGBoost was closest on that day at 7,418 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

#### Calibration by model and forecast decile

**Table 18. Walmart M5 validation forecasts by size.** We group every model's predictions from smallest to largest to see where it tends to predict too much or too little. Compare mean observed sales and mean forecast within each group. The row counts show how much evidence supports each comparison.

| Model | Bin | Rows | Mean observed | Mean forecast |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 1 | 13,806 | 0.234 | 0.071 |
| PCA + Ridge | 2 | 13,805 | 0.314 | 0.331 |
| PCA + Ridge | 3 | 13,805 | 0.455 | 0.530 |
| PCA + Ridge | 4 | 13,806 | 0.572 | 0.719 |
| PCA + Ridge | 5 | 13,805 | 0.811 | 0.929 |
| PCA + Ridge | 6 | 13,805 | 1.032 | 1.196 |
| PCA + Ridge | 7 | 13,806 | 1.410 | 1.550 |
| PCA + Ridge | 8 | 13,805 | 1.912 | 2.110 |
| PCA + Ridge | 9 | 13,805 | 3.093 | 3.262 |
| PCA + Ridge | 10 | 13,806 | 9.568 | 10.429 |
| Decision Tree | 1 | 13,806 | 0.124 | 0.062 |
| Decision Tree | 2 | 13,805 | 0.336 | 0.254 |
| Decision Tree | 3 | 13,805 | 0.458 | 0.419 |
| Decision Tree | 4 | 13,806 | 0.635 | 0.616 |
| Decision Tree | 5 | 13,805 | 0.818 | 0.816 |
| Decision Tree | 6 | 13,805 | 1.101 | 1.077 |
| Decision Tree | 7 | 13,806 | 1.408 | 1.461 |
| Decision Tree | 8 | 13,805 | 1.885 | 2.066 |
| Decision Tree | 9 | 13,805 | 3.145 | 3.291 |
| Decision Tree | 10 | 13,806 | 9.490 | 10.577 |
| Random Forest | 1 | 13,806 | 0.146 | 0.073 |
| Random Forest | 2 | 13,805 | 0.294 | 0.286 |
| Random Forest | 3 | 13,805 | 0.421 | 0.470 |
| Random Forest | 4 | 13,806 | 0.613 | 0.625 |
| Random Forest | 5 | 13,805 | 0.793 | 0.836 |
| Random Forest | 6 | 13,805 | 1.070 | 1.115 |
| Random Forest | 7 | 13,806 | 1.383 | 1.470 |
| Random Forest | 8 | 13,805 | 1.947 | 2.028 |
| Random Forest | 9 | 13,805 | 3.142 | 3.268 |
| Random Forest | 10 | 13,806 | 9.591 | 10.513 |
| AdaBoost | 1 | 13,806 | 0.462 | 0.866 |
| AdaBoost | 2 | 13,805 | 0.434 | 0.866 |
| AdaBoost | 3 | 13,805 | 0.463 | 0.866 |
| AdaBoost | 4 | 13,806 | 0.514 | 0.866 |
| AdaBoost | 5 | 13,805 | 0.611 | 0.880 |
| AdaBoost | 6 | 13,805 | 1.043 | 1.135 |
| AdaBoost | 7 | 13,806 | 1.354 | 1.491 |
| AdaBoost | 8 | 13,805 | 1.897 | 1.854 |
| AdaBoost | 9 | 13,805 | 3.175 | 3.051 |
| AdaBoost | 10 | 13,806 | 9.447 | 10.445 |
| Gradient Boosting | 1 | 13,806 | 0.220 | 0.331 |
| Gradient Boosting | 2 | 13,805 | 0.386 | 0.373 |
| Gradient Boosting | 3 | 13,805 | 0.420 | 0.483 |
| Gradient Boosting | 4 | 13,806 | 0.582 | 0.625 |
| Gradient Boosting | 5 | 13,805 | 0.768 | 0.808 |
| Gradient Boosting | 6 | 13,805 | 1.022 | 1.057 |
| Gradient Boosting | 7 | 13,806 | 1.379 | 1.354 |
| Gradient Boosting | 8 | 13,805 | 1.930 | 1.817 |
| Gradient Boosting | 9 | 13,805 | 3.142 | 2.763 |
| Gradient Boosting | 10 | 13,806 | 9.552 | 8.857 |
| Histogram Gradient Boosting | 1 | 13,806 | 0.391 | 0.000 |
| Histogram Gradient Boosting | 2 | 13,805 | 0.381 | 0.000 |
| Histogram Gradient Boosting | 3 | 13,805 | 0.437 | 0.000 |
| Histogram Gradient Boosting | 4 | 13,806 | 0.425 | 0.003 |
| Histogram Gradient Boosting | 5 | 13,805 | 0.742 | 0.356 |
| Histogram Gradient Boosting | 6 | 13,805 | 1.095 | 0.823 |
| Histogram Gradient Boosting | 7 | 13,806 | 1.319 | 0.994 |
| Histogram Gradient Boosting | 8 | 13,805 | 1.944 | 1.350 |
| Histogram Gradient Boosting | 9 | 13,805 | 3.108 | 2.571 |
| Histogram Gradient Boosting | 10 | 13,806 | 9.559 | 9.408 |
| XGBoost | 1 | 13,806 | 0.166 | 0.020 |
| XGBoost | 2 | 13,805 | 0.372 | 0.120 |
| XGBoost | 3 | 13,805 | 0.443 | 0.259 |
| XGBoost | 4 | 13,806 | 0.580 | 0.393 |
| XGBoost | 5 | 13,805 | 0.786 | 0.561 |
| XGBoost | 6 | 13,805 | 1.040 | 0.789 |
| XGBoost | 7 | 13,806 | 1.386 | 1.082 |
| XGBoost | 8 | 13,805 | 1.924 | 1.550 |
| XGBoost | 9 | 13,805 | 3.116 | 2.636 |
| XGBoost | 10 | 13,806 | 9.587 | 9.133 |
| LightGBM L1 | 1 | 13,806 | 0.384 | 0.000 |
| LightGBM L1 | 2 | 13,805 | 0.311 | 0.000 |
| LightGBM L1 | 3 | 13,805 | 0.416 | 0.000 |
| LightGBM L1 | 4 | 13,806 | 0.552 | 0.015 |
| LightGBM L1 | 5 | 13,805 | 0.752 | 0.392 |
| LightGBM L1 | 6 | 13,805 | 1.110 | 0.870 |
| LightGBM L1 | 7 | 13,806 | 1.250 | 0.995 |
| LightGBM L1 | 8 | 13,805 | 1.952 | 1.330 |
| LightGBM L1 | 9 | 13,805 | 3.112 | 2.571 |
| LightGBM L1 | 10 | 13,806 | 9.562 | 9.420 |

#### Store - WAPE for every model

**Table 19. Walmart M5 validation error by store.** We show each store separately to check whether a good overall score hides local problems. Read across a row to compare models on the same store. Use observed sales to judge the scale behind its percentage.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CA_1 | 71,766 | 73.08% | 73.44% | 71.64% | 79.24% | 69.99% | 64.30% | 65.47% | 63.97% |
| CA_2 | 64,719 | 75.57% | 75.00% | 73.32% | 82.48% | 73.17% | 66.76% | 68.54% | 66.39% |
| CA_3 | 96,940 | 70.46% | 71.50% | 69.87% | 74.60% | 66.74% | 62.89% | 64.11% | 62.61% |
| CA_4 | 34,414 | 100.41% | 96.84% | 95.37% | 113.94% | 96.16% | 80.51% | 85.67% | 80.18% |

#### Training zero-sales frequency - WAPE for every model

**Table 20. Walmart M5 validation error by training zero-sales frequency.** We grouped series by how often they sold nothing during training to see which models handle intermittent sales. Read across each row for a fair comparison within the same group. The observed-sales column gives the error denominator.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25–75% | 108,364 | 94.49% | 92.19% | 90.52% | 102.00% | 91.04% | 80.20% | 83.51% | 79.97% |
| 75%+ | 5,942 | 162.27% | 142.20% | 141.34% | 241.91% | 164.62% | 96.92% | 119.24% | 96.95% |
| <25% | 153,533 | 60.04% | 62.23% | 60.52% | 63.09% | 56.62% | 55.59% | 55.62% | 55.20% |

#### Where each model has difficulty

**Table 21. Walmart M5 validation concentration of forecast error.** Overall bias shows whether a model over- or underforecasts total sales. We pair each difficult group's WAPE with its share of all error so a large percentage on a small group does not dominate the diagnosis.

| Model | Overall bias | Low-volume WAPE | Low-volume error share | Highest-WAPE store | Store error share |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | +8.89% | 139.79% | 15.01% | CA_4 (100.41%) | 16.92% |
| Decision Tree | +6.39% | 127.35% | 13.69% | CA_4 (96.84%) | 16.35% |
| Random Forest | +6.62% | 126.81% | 13.94% | CA_4 (95.37%) | 16.46% |
| AdaBoost | +15.05% | 177.70% | 17.57% | CA_4 (113.94%) | 17.68% |
| Gradient Boosting | -4.80% | 137.59% | 15.44% | CA_4 (96.16%) | 16.94% |
| Histogram Gradient Boosting | -20.09% | 97.96% | 12.06% | CA_4 (80.51%) | 15.56% |
| XGBoost | -14.73% | 112.36% | 13.46% | CA_4 (85.67%) | 16.11% |
| LightGBM L1 | -19.63% | 98.15% | 12.14% | CA_4 (80.18%) | 15.57% |

The percentage of all error helps put high group WAPE in context. A group with few sales can have high WAPE and still contribute little to the total miss. The calibration table shows which forecast ranges are systematically high or low.

### M5 - test

![Walmart M5 test daily predictions](figures/m5_test_all_models_1.png)

**Figure A3. Walmart M5 test, group 1.** Plotting these models on the same dates shows how they respond to daily peaks. On 2016-03-26, the highest recorded day in this test window, 4 of the 4 models forecast less than the 11,647 units recorded. Decision Tree was closest on that day at 9,549 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

![Walmart M5 test daily predictions](figures/m5_test_all_models_2.png)

**Figure A4. Walmart M5 test, group 2.** Plotting these models on the same dates shows how they respond to daily peaks. On 2016-03-26, the highest recorded day in this test window, 4 of the 4 models forecast less than the 11,647 units recorded. Gradient Boosting was closest on that day at 7,807 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

#### Calibration by model and forecast decile

**Table 22. Walmart M5 test forecasts by size.** We group every model's predictions from smallest to largest to see where it tends to predict too much or too little. Compare mean observed sales and mean forecast within each group. The row counts show how much evidence supports each comparison.

| Model | Bin | Rows | Mean observed | Mean forecast |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 1 | 53,579 | 0.429 | 0.244 |
| PCA + Ridge | 2 | 53,578 | 0.539 | 0.520 |
| PCA + Ridge | 3 | 53,578 | 0.685 | 0.722 |
| PCA + Ridge | 4 | 53,578 | 0.846 | 0.927 |
| PCA + Ridge | 5 | 53,578 | 1.062 | 1.163 |
| PCA + Ridge | 6 | 53,578 | 1.358 | 1.458 |
| PCA + Ridge | 7 | 53,578 | 1.746 | 1.872 |
| PCA + Ridge | 8 | 53,578 | 2.455 | 2.540 |
| PCA + Ridge | 9 | 53,578 | 3.886 | 3.872 |
| PCA + Ridge | 10 | 53,578 | 11.725 | 11.365 |
| Decision Tree | 1 | 53,579 | 0.435 | 0.226 |
| Decision Tree | 2 | 53,578 | 0.505 | 0.399 |
| Decision Tree | 3 | 53,578 | 0.663 | 0.599 |
| Decision Tree | 4 | 53,578 | 0.847 | 0.779 |
| Decision Tree | 5 | 53,578 | 1.079 | 0.994 |
| Decision Tree | 6 | 53,578 | 1.430 | 1.318 |
| Decision Tree | 7 | 53,578 | 1.790 | 1.738 |
| Decision Tree | 8 | 53,578 | 2.446 | 2.423 |
| Decision Tree | 9 | 53,578 | 3.897 | 3.824 |
| Decision Tree | 10 | 53,578 | 11.638 | 11.631 |
| Random Forest | 1 | 53,579 | 0.415 | 0.239 |
| Random Forest | 2 | 53,578 | 0.475 | 0.429 |
| Random Forest | 3 | 53,578 | 0.642 | 0.623 |
| Random Forest | 4 | 53,578 | 0.815 | 0.795 |
| Random Forest | 5 | 53,578 | 1.066 | 1.035 |
| Random Forest | 6 | 53,578 | 1.359 | 1.345 |
| Random Forest | 7 | 53,578 | 1.765 | 1.739 |
| Random Forest | 8 | 53,578 | 2.483 | 2.417 |
| Random Forest | 9 | 53,578 | 3.960 | 3.826 |
| Random Forest | 10 | 53,578 | 11.751 | 11.573 |
| AdaBoost | 1 | 53,579 | 0.648 | 0.866 |
| AdaBoost | 2 | 53,578 | 0.706 | 0.866 |
| AdaBoost | 3 | 53,578 | 0.648 | 0.866 |
| AdaBoost | 4 | 53,578 | 0.643 | 0.866 |
| AdaBoost | 5 | 53,578 | 1.056 | 0.943 |
| AdaBoost | 6 | 53,578 | 1.342 | 1.306 |
| AdaBoost | 7 | 53,578 | 1.798 | 1.577 |
| AdaBoost | 8 | 53,578 | 2.443 | 2.170 |
| AdaBoost | 9 | 53,578 | 3.943 | 3.600 |
| AdaBoost | 10 | 53,578 | 11.501 | 11.159 |
| Gradient Boosting | 1 | 53,579 | 0.499 | 0.341 |
| Gradient Boosting | 2 | 53,578 | 0.545 | 0.445 |
| Gradient Boosting | 3 | 53,578 | 0.645 | 0.586 |
| Gradient Boosting | 4 | 53,578 | 0.826 | 0.750 |
| Gradient Boosting | 5 | 53,578 | 1.062 | 0.954 |
| Gradient Boosting | 6 | 53,578 | 1.349 | 1.218 |
| Gradient Boosting | 7 | 53,578 | 1.762 | 1.553 |
| Gradient Boosting | 8 | 53,578 | 2.469 | 2.112 |
| Gradient Boosting | 9 | 53,578 | 3.943 | 3.253 |
| Gradient Boosting | 10 | 53,578 | 11.630 | 9.679 |
| Histogram Gradient Boosting | 1 | 53,579 | 0.571 | 0.000 |
| Histogram Gradient Boosting | 2 | 53,578 | 0.634 | 0.000 |
| Histogram Gradient Boosting | 3 | 53,578 | 0.583 | 0.001 |
| Histogram Gradient Boosting | 4 | 53,578 | 0.805 | 0.265 |
| Histogram Gradient Boosting | 5 | 53,578 | 1.096 | 0.821 |
| Histogram Gradient Boosting | 6 | 53,578 | 1.300 | 0.994 |
| Histogram Gradient Boosting | 7 | 53,578 | 1.738 | 1.146 |
| Histogram Gradient Boosting | 8 | 53,578 | 2.450 | 1.818 |
| Histogram Gradient Boosting | 9 | 53,578 | 3.908 | 3.189 |
| Histogram Gradient Boosting | 10 | 53,578 | 11.645 | 10.489 |
| XGBoost | 1 | 53,579 | 0.498 | 0.093 |
| XGBoost | 2 | 53,578 | 0.512 | 0.278 |
| XGBoost | 3 | 53,578 | 0.642 | 0.428 |
| XGBoost | 4 | 53,578 | 0.806 | 0.585 |
| XGBoost | 5 | 53,578 | 1.057 | 0.784 |
| XGBoost | 6 | 53,578 | 1.365 | 1.039 |
| XGBoost | 7 | 53,578 | 1.766 | 1.383 |
| XGBoost | 8 | 53,578 | 2.472 | 1.979 |
| XGBoost | 9 | 53,578 | 3.930 | 3.269 |
| XGBoost | 10 | 53,578 | 11.682 | 10.366 |
| LightGBM L1 | 1 | 53,579 | 0.562 | 0.000 |
| LightGBM L1 | 2 | 53,578 | 0.601 | 0.000 |
| LightGBM L1 | 3 | 53,578 | 0.648 | 0.008 |
| LightGBM L1 | 4 | 53,578 | 0.825 | 0.324 |
| LightGBM L1 | 5 | 53,578 | 1.070 | 0.911 |
| LightGBM L1 | 6 | 53,578 | 1.273 | 1.000 |
| LightGBM L1 | 7 | 53,578 | 1.738 | 1.102 |
| LightGBM L1 | 8 | 53,578 | 2.453 | 1.811 |
| LightGBM L1 | 9 | 53,578 | 3.914 | 3.180 |
| LightGBM L1 | 10 | 53,578 | 11.645 | 10.503 |

#### Store - WAPE for every model

**Table 23. Walmart M5 test error by store.** We show each store separately to check whether a good overall score hides local problems. Read across a row to compare models on the same store. Use observed sales to judge the scale behind its percentage.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CA_1 | 354,403 | 64.00% | 63.86% | 62.14% | 67.19% | 62.96% | 59.43% | 60.29% | 59.39% |
| CA_2 | 316,029 | 66.58% | 66.03% | 64.70% | 70.38% | 65.52% | 61.69% | 62.80% | 61.73% |
| CA_3 | 470,413 | 58.30% | 59.11% | 57.01% | 60.55% | 58.47% | 55.46% | 56.90% | 55.44% |
| CA_4 | 184,119 | 83.78% | 80.93% | 79.53% | 87.31% | 79.76% | 72.66% | 75.91% | 72.60% |

#### Training zero-sales frequency - WAPE for every model

**Table 24. Walmart M5 test error by training zero-sales frequency.** We grouped series by how often they sold nothing during training to see which models handle intermittent sales. Read across each row for a fair comparison within the same group. The observed-sales column gives the error denominator.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25–75% | 546,141 | 83.71% | 81.89% | 80.47% | 85.59% | 79.88% | 75.28% | 77.07% | 75.19% |
| 75%+ | 35,320 | 136.89% | 125.75% | 124.70% | 163.86% | 128.21% | 93.62% | 110.78% | 93.77% |
| <25% | 743,503 | 48.45% | 49.82% | 47.85% | 51.22% | 49.83% | 47.89% | 48.35% | 47.92% |

#### Where each model has difficulty

**Table 25. Walmart M5 test concentration of forecast error.** Overall bias shows whether a model over- or underforecasts total sales. We pair each difficult group's WAPE with its share of all error so a large percentage on a small group does not dominate the diagnosis.

| Model | Overall bias | Low-volume WAPE | Low-volume error share | Highest-WAPE store | Store error share |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | -0.19% | 124.02% | 16.26% | CA_4 (83.78%) | 17.82% |
| Decision Tree | -3.23% | 115.40% | 15.19% | CA_4 (80.93%) | 17.28% |
| Random Forest | -2.87% | 114.25% | 15.45% | CA_4 (79.53%) | 17.45% |
| AdaBoost | -2.07% | 136.45% | 17.09% | CA_4 (87.31%) | 17.74% |
| Gradient Boosting | -15.51% | 115.96% | 15.45% | CA_4 (79.76%) | 17.24% |
| Histogram Gradient Boosting | -24.29% | 94.27% | 13.37% | CA_4 (72.66%) | 16.72% |
| XGBoost | -18.30% | 105.35% | 14.59% | CA_4 (75.91%) | 17.05% |
| LightGBM L1 | -23.82% | 94.49% | 13.41% | CA_4 (72.60%) | 16.71% |

The percentage of all error helps put high group WAPE in context. A group with few sales can have high WAPE and still contribute little to the total miss. The calibration table shows which forecast ranges are systematically high or low.

### FAVORITA - validation

![Favorita validation daily predictions](figures/favorita_validation_all_models_1.png)

**Figure A5. Favorita validation, group 1.** Plotting these models on the same dates shows how they respond to daily peaks. On 2017-02-05, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 459,714 units recorded. Decision Tree was closest on that day at 447,387 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

![Favorita validation daily predictions](figures/favorita_validation_all_models_2.png)

**Figure A6. Favorita validation, group 2.** Plotting these models on the same dates shows how they respond to daily peaks. On 2017-02-05, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 459,714 units recorded. LightGBM L1 was closest on that day at 380,300 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

#### Calibration by model and forecast decile

**Table 26. Favorita validation forecasts by size.** We group every model's predictions from smallest to largest to see where it tends to predict too much or too little. Compare mean observed sales and mean forecast within each group. The row counts show how much evidence supports each comparison.

| Model | Bin | Rows | Mean observed | Mean forecast |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 1 | 2,655 | 5.693 | 0.000 |
| PCA + Ridge | 2 | 2,654 | 6.369 | 0.000 |
| PCA + Ridge | 3 | 2,654 | 9.552 | 0.000 |
| PCA + Ridge | 4 | 2,655 | 13.902 | 6.953 |
| PCA + Ridge | 5 | 2,654 | 30.268 | 30.466 |
| PCA + Ridge | 6 | 2,654 | 92.530 | 91.856 |
| PCA + Ridge | 7 | 2,655 | 185.935 | 204.563 |
| PCA + Ridge | 8 | 2,654 | 366.529 | 404.078 |
| PCA + Ridge | 9 | 2,654 | 784.764 | 865.126 |
| PCA + Ridge | 10 | 2,655 | 3602.690 | 3984.987 |
| Decision Tree | 1 | 2,655 | 0.832 | 0.710 |
| Decision Tree | 2 | 2,654 | 3.229 | 3.004 |
| Decision Tree | 3 | 2,654 | 7.336 | 7.428 |
| Decision Tree | 4 | 2,655 | 15.540 | 16.183 |
| Decision Tree | 5 | 2,654 | 36.855 | 39.275 |
| Decision Tree | 6 | 2,654 | 92.364 | 93.281 |
| Decision Tree | 7 | 2,655 | 181.720 | 198.001 |
| Decision Tree | 8 | 2,654 | 366.448 | 380.650 |
| Decision Tree | 9 | 2,654 | 786.388 | 816.938 |
| Decision Tree | 10 | 2,655 | 3607.521 | 3769.859 |
| Random Forest | 1 | 2,655 | 0.696 | 0.952 |
| Random Forest | 2 | 2,654 | 3.073 | 3.271 |
| Random Forest | 3 | 2,654 | 7.599 | 8.526 |
| Random Forest | 4 | 2,655 | 15.756 | 18.723 |
| Random Forest | 5 | 2,654 | 36.292 | 44.666 |
| Random Forest | 6 | 2,654 | 88.478 | 97.288 |
| Random Forest | 7 | 2,655 | 181.020 | 196.790 |
| Random Forest | 8 | 2,654 | 366.051 | 382.345 |
| Random Forest | 9 | 2,654 | 786.670 | 823.315 |
| Random Forest | 10 | 2,655 | 3612.598 | 3745.625 |
| AdaBoost | 1 | 2,655 | 7.165 | 21.511 |
| AdaBoost | 2 | 2,654 | 7.955 | 21.511 |
| AdaBoost | 3 | 2,654 | 8.957 | 21.511 |
| AdaBoost | 4 | 2,655 | 12.995 | 21.511 |
| AdaBoost | 5 | 2,654 | 39.359 | 79.573 |
| AdaBoost | 6 | 2,654 | 83.285 | 193.260 |
| AdaBoost | 7 | 2,655 | 176.441 | 306.642 |
| AdaBoost | 8 | 2,654 | 378.500 | 371.481 |
| AdaBoost | 9 | 2,654 | 774.794 | 712.771 |
| AdaBoost | 10 | 2,655 | 3608.782 | 3789.771 |
| Gradient Boosting | 1 | 2,655 | 2.046 | 5.541 |
| Gradient Boosting | 2 | 2,654 | 2.129 | 5.559 |
| Gradient Boosting | 3 | 2,654 | 7.054 | 7.542 |
| Gradient Boosting | 4 | 2,655 | 14.338 | 14.736 |
| Gradient Boosting | 5 | 2,654 | 36.156 | 39.141 |
| Gradient Boosting | 6 | 2,654 | 87.127 | 89.414 |
| Gradient Boosting | 7 | 2,655 | 182.673 | 187.433 |
| Gradient Boosting | 8 | 2,654 | 364.836 | 370.756 |
| Gradient Boosting | 9 | 2,654 | 790.602 | 787.259 |
| Gradient Boosting | 10 | 2,655 | 3611.271 | 3046.691 |
| Histogram Gradient Boosting | 1 | 2,655 | 0.708 | 0.245 |
| Histogram Gradient Boosting | 2 | 2,654 | 3.098 | 2.107 |
| Histogram Gradient Boosting | 3 | 2,654 | 7.145 | 5.413 |
| Histogram Gradient Boosting | 4 | 2,655 | 14.684 | 12.450 |
| Histogram Gradient Boosting | 5 | 2,654 | 35.891 | 31.991 |
| Histogram Gradient Boosting | 6 | 2,654 | 86.929 | 82.623 |
| Histogram Gradient Boosting | 7 | 2,655 | 182.967 | 179.225 |
| Histogram Gradient Boosting | 8 | 2,654 | 363.980 | 364.998 |
| Histogram Gradient Boosting | 9 | 2,654 | 788.561 | 791.091 |
| Histogram Gradient Boosting | 10 | 2,655 | 3614.268 | 3578.980 |
| XGBoost | 1 | 2,655 | 0.788 | 0.562 |
| XGBoost | 2 | 2,654 | 3.020 | 2.483 |
| XGBoost | 3 | 2,654 | 7.123 | 6.736 |
| XGBoost | 4 | 2,655 | 14.557 | 14.382 |
| XGBoost | 5 | 2,654 | 35.456 | 34.977 |
| XGBoost | 6 | 2,654 | 86.531 | 84.375 |
| XGBoost | 7 | 2,655 | 182.860 | 183.695 |
| XGBoost | 8 | 2,654 | 363.001 | 364.845 |
| XGBoost | 9 | 2,654 | 787.459 | 782.525 |
| XGBoost | 10 | 2,655 | 3617.435 | 3279.693 |
| LightGBM L1 | 1 | 2,655 | 0.678 | 0.204 |
| LightGBM L1 | 2 | 2,654 | 3.048 | 2.135 |
| LightGBM L1 | 3 | 2,654 | 7.081 | 5.796 |
| LightGBM L1 | 4 | 2,655 | 14.808 | 12.723 |
| LightGBM L1 | 5 | 2,654 | 35.458 | 31.988 |
| LightGBM L1 | 6 | 2,654 | 86.688 | 82.564 |
| LightGBM L1 | 7 | 2,655 | 183.033 | 181.832 |
| LightGBM L1 | 8 | 2,654 | 364.523 | 368.014 |
| LightGBM L1 | 9 | 2,654 | 787.409 | 789.614 |
| LightGBM L1 | 10 | 2,655 | 3615.506 | 3617.510 |

#### Store - WAPE for every model

**Table 27. Favorita validation error by store.** We show each store separately to check whether a good overall score hides local problems. Read across a row to compare models on the same store. Use observed sales to judge the scale behind its percentage.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 131,007 | 16.73% | 14.51% | 11.97% | 24.58% | 13.69% | 12.94% | 13.37% | 13.62% |
| 10.0 | 67,322 | 27.73% | 24.60% | 21.26% | 60.29% | 21.77% | 21.91% | 17.99% | 20.24% |
| 11.0 | 444,547 | 18.98% | 15.25% | 13.26% | 21.39% | 21.83% | 14.95% | 17.23% | 15.21% |
| 12.0 | 149,849 | 15.67% | 13.20% | 12.20% | 26.22% | 15.01% | 11.50% | 11.05% | 12.41% |
| 13.0 | 74,416 | 19.98% | 17.07% | 16.01% | 43.19% | 17.47% | 17.79% | 15.18% | 16.27% |
| 14.0 | 62,606 | 30.83% | 26.75% | 23.07% | 57.54% | 21.19% | 19.48% | 18.40% | 19.41% |
| 15.0 | 117,119 | 20.83% | 24.15% | 20.81% | 43.48% | 17.07% | 16.81% | 15.33% | 16.59% |
| 16.0 | 123,918 | 22.27% | 17.85% | 18.39% | 41.07% | 18.09% | 16.53% | 15.70% | 15.48% |
| 17.0 | 132,783 | 20.54% | 18.45% | 15.11% | 31.88% | 17.43% | 14.91% | 14.34% | 14.98% |
| 18.0 | 155,171 | 24.72% | 21.18% | 18.07% | 32.41% | 22.08% | 17.30% | 16.53% | 17.02% |
| 19.0 | 189,921 | 29.15% | 23.85% | 22.74% | 34.50% | 23.42% | 21.98% | 21.68% | 22.20% |
| 2.0 | 229,068 | 18.57% | 12.44% | 12.15% | 20.76% | 13.55% | 11.84% | 12.02% | 11.88% |
| 20.0 | 56,306 | 37.92% | 25.11% | 20.80% | 54.97% | 21.08% | 17.26% | 17.70% | 18.96% |
| 21.0 | 315,153 | 22.30% | 14.88% | 14.48% | 23.56% | 16.25% | 13.52% | 13.20% | 13.05% |
| 23.0 | 118,586 | 15.30% | 15.80% | 14.26% | 23.62% | 12.19% | 13.23% | 12.99% | 12.30% |
| 24.0 | 24,520 | 23.65% | 18.03% | 16.00% | 34.12% | 17.78% | 18.49% | 16.49% | 17.36% |
| 25.0 | 101,531 | 40.55% | 38.81% | 35.41% | 50.71% | 32.25% | 32.18% | 31.89% | 32.05% |
| 26.0 | 81,862 | 44.56% | 33.77% | 30.11% | 42.78% | 30.90% | 28.22% | 24.03% | 27.70% |
| 27.0 | 234,745 | 17.05% | 13.81% | 11.12% | 21.96% | 13.12% | 11.77% | 11.28% | 11.19% |
| 28.0 | 525,605 | 22.98% | 18.09% | 16.67% | 24.67% | 18.27% | 16.46% | 15.79% | 16.03% |
| 29.0 | 110,895 | 24.82% | 17.95% | 15.71% | 38.91% | 16.66% | 15.38% | 15.06% | 15.74% |
| 3.0 | 552,012 | 21.40% | 14.69% | 13.87% | 18.07% | 32.53% | 15.54% | 27.03% | 14.91% |
| 30.0 | 107,969 | 25.15% | 19.46% | 18.82% | 33.14% | 18.64% | 19.58% | 17.50% | 18.79% |
| 31.0 | 140,695 | 32.38% | 25.78% | 23.16% | 39.30% | 20.67% | 20.00% | 17.13% | 20.10% |
| 32.0 | 36,758 | 31.49% | 27.90% | 24.44% | 78.35% | 27.84% | 24.35% | 23.29% | 24.39% |
| 33.0 | 177,981 | 25.91% | 21.09% | 17.84% | 40.45% | 18.55% | 17.60% | 15.93% | 17.58% |
| 34.0 | 93,088 | 23.74% | 19.35% | 17.12% | 39.11% | 17.80% | 16.69% | 16.24% | 16.59% |
| 35.0 | 97,479 | 25.81% | 26.60% | 23.50% | 36.83% | 24.80% | 24.89% | 22.95% | 23.32% |
| 36.0 | 279,151 | 22.23% | 16.17% | 14.10% | 24.99% | 15.95% | 14.26% | 14.66% | 13.38% |
| 37.0 | 259,754 | 14.91% | 13.87% | 12.07% | 21.56% | 11.67% | 12.15% | 11.54% | 12.19% |
| 38.0 | 194,903 | 26.10% | 21.65% | 19.65% | 30.78% | 17.51% | 17.10% | 16.29% | 17.06% |
| 39.0 | 274,681 | 27.49% | 22.46% | 20.45% | 31.29% | 19.82% | 19.13% | 19.97% | 18.01% |
| 4.0 | 316,203 | 18.61% | 13.10% | 13.56% | 19.39% | 13.29% | 12.70% | 11.46% | 12.24% |
| 40.0 | 560,243 | 18.75% | 18.09% | 15.70% | 21.63% | 17.07% | 15.68% | 15.30% | 15.24% |
| 41.0 | 129,792 | 17.20% | 15.43% | 12.85% | 26.49% | 14.37% | 14.23% | 13.06% | 13.02% |
| 43.0 | 455,571 | 20.34% | 15.34% | 14.77% | 24.50% | 18.44% | 15.97% | 15.73% | 15.56% |
| 44.0 | 1,020,394 | 23.26% | 16.20% | 16.46% | 21.18% | 43.09% | 22.48% | 37.65% | 19.92% |
| 45.0 | 984,964 | 19.61% | 12.83% | 12.14% | 15.48% | 27.61% | 14.89% | 23.48% | 14.61% |
| 46.0 | 231,907 | 25.94% | 17.96% | 16.77% | 32.06% | 17.27% | 17.35% | 14.63% | 16.09% |
| 47.0 | 123,627 | 41.34% | 30.78% | 24.20% | 36.27% | 18.14% | 15.93% | 14.80% | 15.77% |
| 48.0 | 427,762 | 28.51% | 21.57% | 19.87% | 30.76% | 25.96% | 19.94% | 23.46% | 19.11% |
| 49.0 | 920,193 | 17.14% | 11.43% | 11.71% | 14.13% | 27.24% | 14.18% | 21.93% | 12.83% |
| 5.0 | 249,323 | 21.12% | 17.71% | 16.13% | 30.90% | 13.90% | 12.81% | 11.47% | 12.73% |
| 50.0 | 134,365 | 38.51% | 27.71% | 22.97% | 36.56% | 16.88% | 15.27% | 14.73% | 14.93% |
| 51.0 | 497,821 | 18.99% | 14.11% | 12.71% | 18.21% | 12.75% | 13.09% | 15.52% | 12.45% |
| 53.0 | 277,282 | 19.02% | 15.46% | 12.93% | 20.49% | 15.44% | 13.30% | 14.00% | 12.79% |
| 54.0 | 203,507 | 22.04% | 16.44% | 14.59% | 30.14% | 17.23% | 14.94% | 13.29% | 14.08% |
| 6.0 | 370,021 | 20.32% | 15.54% | 13.00% | 22.79% | 14.32% | 11.19% | 12.36% | 10.93% |
| 7.0 | 132,855 | 12.09% | 13.31% | 11.10% | 19.26% | 12.77% | 12.68% | 11.69% | 12.29% |
| 8.0 | 391,089 | 16.42% | 13.54% | 11.17% | 17.03% | 14.40% | 12.55% | 13.22% | 12.02% |
| 9.0 | 446,194 | 21.05% | 19.37% | 17.28% | 20.69% | 23.19% | 16.60% | 19.75% | 16.44% |

#### Training zero-sales frequency - WAPE for every model

**Table 28. Favorita validation error by training zero-sales frequency.** We grouped series by how often they sold nothing during training to see which models handle intermittent sales. Read across each row for a fair comparison within the same group. The observed-sales column gives the error denominator.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25–75% | 1,568,413 | 24.01% | 18.50% | 16.82% | 36.51% | 17.73% | 15.57% | 15.28% | 15.11% |
| 75%+ | 958 | 548.44% | 202.32% | 192.68% | 3773.20% | 921.35% | 94.34% | 142.53% | 92.07% |
| <25% | 11,965,146 | 21.45% | 16.71% | 15.26% | 22.93% | 22.00% | 16.05% | 19.24% | 15.41% |

#### Where each model has difficulty

**Table 29. Favorita validation concentration of forecast error.** Overall bias shows whether a model over- or underforecasts total sales. We pair each difficult group's WAPE with its share of all error so a large percentage on a small group does not dominate the diagnosis.

| Model | Overall bias | Low-volume WAPE | Low-volume error share | Highest-WAPE store | Store error share |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | +9.61% | 125.28% | 1.85% | 26.0 (44.56%) | 1.24% |
| Decision Tree | +4.45% | 80.46% | 1.53% | 25.0 (38.81%) | 1.72% |
| Random Forest | +4.38% | 74.75% | 1.56% | 25.0 (35.41%) | 1.72% |
| AdaBoost | +8.66% | 350.94% | 4.56% | 32.0 (78.35%) | 0.86% |
| Gradient Boosting | -10.67% | 90.29% | 1.35% | 44.0 (43.09%) | 15.06% |
| Histogram Gradient Boosting | -0.96% | 50.51% | 1.02% | 25.0 (32.18%) | 1.51% |
| XGBoost | -6.75% | 52.29% | 0.90% | 44.0 (37.65%) | 15.11% |
| LightGBM L1 | -0.11% | 49.12% | 1.03% | 25.0 (32.05%) | 1.56% |

The percentage of all error helps put high group WAPE in context. A group with few sales can have high WAPE and still contribute little to the total miss. The calibration table shows which forecast ranges are systematically high or low.

### FAVORITA - test

![Favorita test daily predictions](figures/favorita_test_all_models_1.png)

**Figure A7. Favorita test, group 1.** Plotting these models on the same dates shows how they respond to daily peaks. On 2017-04-01, the highest recorded day in this test window, 4 of the 4 models forecast less than the 562,706 units recorded. Decision Tree was closest on that day at 440,075 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

![Favorita test daily predictions](figures/favorita_test_all_models_2.png)

**Figure A8. Favorita test, group 2.** Plotting these models on the same dates shows how they respond to daily peaks. On 2017-04-01, the highest recorded day in this test window, 4 of the 4 models forecast less than the 562,706 units recorded. LightGBM L1 was closest on that day at 438,521 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

#### Calibration by model and forecast decile

**Table 30. Favorita test forecasts by size.** We group every model's predictions from smallest to largest to see where it tends to predict too much or too little. Compare mean observed sales and mean forecast within each group. The row counts show how much evidence supports each comparison.

| Model | Bin | Rows | Mean observed | Mean forecast |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 1 | 10,681 | 5.417 | 0.000 |
| PCA + Ridge | 2 | 10,681 | 8.621 | 0.750 |
| PCA + Ridge | 3 | 10,681 | 11.217 | 12.315 |
| PCA + Ridge | 4 | 10,680 | 16.079 | 28.232 |
| PCA + Ridge | 5 | 10,681 | 28.284 | 48.990 |
| PCA + Ridge | 6 | 10,681 | 78.569 | 94.633 |
| PCA + Ridge | 7 | 10,680 | 182.168 | 196.728 |
| PCA + Ridge | 8 | 10,681 | 366.646 | 389.401 |
| PCA + Ridge | 9 | 10,681 | 797.375 | 839.143 |
| PCA + Ridge | 10 | 10,681 | 3733.873 | 3863.062 |
| Decision Tree | 1 | 10,681 | 1.584 | 0.931 |
| Decision Tree | 2 | 10,681 | 4.625 | 3.616 |
| Decision Tree | 3 | 10,681 | 8.198 | 7.809 |
| Decision Tree | 4 | 10,680 | 16.744 | 16.590 |
| Decision Tree | 5 | 10,681 | 36.787 | 38.471 |
| Decision Tree | 6 | 10,681 | 87.639 | 89.375 |
| Decision Tree | 7 | 10,680 | 178.741 | 191.117 |
| Decision Tree | 8 | 10,681 | 370.345 | 373.998 |
| Decision Tree | 9 | 10,681 | 791.492 | 808.377 |
| Decision Tree | 10 | 10,681 | 3732.093 | 3783.332 |
| Random Forest | 1 | 10,681 | 1.455 | 1.179 |
| Random Forest | 2 | 10,681 | 4.687 | 4.306 |
| Random Forest | 3 | 10,681 | 8.419 | 9.010 |
| Random Forest | 4 | 10,680 | 17.111 | 18.657 |
| Random Forest | 5 | 10,681 | 37.062 | 42.791 |
| Random Forest | 6 | 10,681 | 81.789 | 91.509 |
| Random Forest | 7 | 10,680 | 183.002 | 190.642 |
| Random Forest | 8 | 10,681 | 365.699 | 374.788 |
| Random Forest | 9 | 10,681 | 793.131 | 808.234 |
| Random Forest | 10 | 10,681 | 3735.894 | 3751.677 |
| AdaBoost | 1 | 10,681 | 11.025 | 21.511 |
| AdaBoost | 2 | 10,681 | 10.119 | 21.511 |
| AdaBoost | 3 | 10,681 | 10.832 | 21.511 |
| AdaBoost | 4 | 10,680 | 14.640 | 21.511 |
| AdaBoost | 5 | 10,681 | 27.516 | 30.157 |
| AdaBoost | 6 | 10,681 | 83.061 | 190.141 |
| AdaBoost | 7 | 10,680 | 176.929 | 274.673 |
| AdaBoost | 8 | 10,681 | 369.210 | 366.026 |
| AdaBoost | 9 | 10,681 | 798.035 | 676.298 |
| AdaBoost | 10 | 10,681 | 3726.880 | 3788.740 |
| Gradient Boosting | 1 | 10,681 | 2.438 | 5.541 |
| Gradient Boosting | 2 | 10,681 | 3.496 | 5.574 |
| Gradient Boosting | 3 | 10,681 | 7.931 | 7.738 |
| Gradient Boosting | 4 | 10,680 | 15.300 | 14.512 |
| Gradient Boosting | 5 | 10,681 | 34.993 | 35.181 |
| Gradient Boosting | 6 | 10,681 | 82.553 | 81.265 |
| Gradient Boosting | 7 | 10,680 | 183.373 | 179.814 |
| Gradient Boosting | 8 | 10,681 | 367.180 | 353.434 |
| Gradient Boosting | 9 | 10,681 | 797.844 | 770.386 |
| Gradient Boosting | 10 | 10,681 | 3733.141 | 3180.509 |
| Histogram Gradient Boosting | 1 | 10,681 | 1.717 | 0.430 |
| Histogram Gradient Boosting | 2 | 10,681 | 4.148 | 2.841 |
| Histogram Gradient Boosting | 3 | 10,681 | 7.994 | 6.541 |
| Histogram Gradient Boosting | 4 | 10,680 | 15.449 | 14.131 |
| Histogram Gradient Boosting | 5 | 10,681 | 35.495 | 32.037 |
| Histogram Gradient Boosting | 6 | 10,681 | 82.370 | 80.035 |
| Histogram Gradient Boosting | 7 | 10,680 | 183.439 | 178.615 |
| Histogram Gradient Boosting | 8 | 10,681 | 366.806 | 359.825 |
| Histogram Gradient Boosting | 9 | 10,681 | 798.947 | 788.121 |
| Histogram Gradient Boosting | 10 | 10,681 | 3731.883 | 3658.931 |
| XGBoost | 1 | 10,681 | 1.540 | 0.799 |
| XGBoost | 2 | 10,681 | 4.096 | 3.064 |
| XGBoost | 3 | 10,681 | 7.827 | 7.160 |
| XGBoost | 4 | 10,680 | 15.499 | 14.756 |
| XGBoost | 5 | 10,681 | 34.955 | 34.644 |
| XGBoost | 6 | 10,681 | 82.357 | 82.567 |
| XGBoost | 7 | 10,680 | 182.702 | 181.593 |
| XGBoost | 8 | 10,681 | 366.136 | 360.568 |
| XGBoost | 9 | 10,681 | 795.901 | 778.744 |
| XGBoost | 10 | 10,681 | 3737.237 | 3343.980 |
| LightGBM L1 | 1 | 10,681 | 1.536 | 0.434 |
| LightGBM L1 | 2 | 10,681 | 4.465 | 2.796 |
| LightGBM L1 | 3 | 10,681 | 7.803 | 6.624 |
| LightGBM L1 | 4 | 10,680 | 15.509 | 14.072 |
| LightGBM L1 | 5 | 10,681 | 35.200 | 31.746 |
| LightGBM L1 | 6 | 10,681 | 82.243 | 80.306 |
| LightGBM L1 | 7 | 10,680 | 183.051 | 179.196 |
| LightGBM L1 | 8 | 10,681 | 366.033 | 359.664 |
| LightGBM L1 | 9 | 10,681 | 798.558 | 785.538 |
| LightGBM L1 | 10 | 10,681 | 3733.849 | 3678.642 |

#### Store - WAPE for every model

**Table 31. Favorita test error by store.** We show each store separately to check whether a good overall score hides local problems. Read across a row to compare models on the same store. Use observed sales to judge the scale behind its percentage.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 515,414 | 19.13% | 14.88% | 13.06% | 22.73% | 13.31% | 13.49% | 13.91% | 13.41% |
| 10.0 | 287,899 | 25.53% | 23.49% | 20.56% | 51.29% | 20.72% | 19.66% | 17.90% | 18.30% |
| 11.0 | 1,929,506 | 18.35% | 18.16% | 15.09% | 21.88% | 22.08% | 15.86% | 19.23% | 16.07% |
| 12.0 | 651,601 | 14.83% | 14.02% | 12.32% | 22.04% | 12.84% | 11.99% | 10.82% | 11.62% |
| 13.0 | 303,374 | 25.38% | 24.87% | 21.57% | 49.56% | 21.15% | 20.50% | 18.97% | 19.94% |
| 14.0 | 250,292 | 24.48% | 20.34% | 18.44% | 47.06% | 18.78% | 18.87% | 17.09% | 18.16% |
| 15.0 | 478,432 | 22.59% | 18.89% | 17.49% | 37.66% | 17.49% | 17.17% | 15.47% | 16.55% |
| 16.0 | 584,187 | 34.41% | 32.94% | 31.40% | 49.52% | 28.36% | 28.18% | 27.58% | 27.87% |
| 17.0 | 521,024 | 18.36% | 16.17% | 14.50% | 28.25% | 15.49% | 15.11% | 13.42% | 14.46% |
| 18.0 | 637,588 | 19.69% | 18.16% | 16.75% | 30.87% | 15.76% | 15.44% | 14.58% | 15.45% |
| 19.0 | 718,710 | 19.84% | 18.48% | 17.74% | 28.22% | 16.26% | 15.17% | 14.78% | 15.05% |
| 2.0 | 910,871 | 18.97% | 17.98% | 14.65% | 20.40% | 11.79% | 12.39% | 11.50% | 11.93% |
| 20.0 | 224,905 | 22.56% | 18.00% | 15.58% | 47.30% | 16.42% | 15.73% | 14.75% | 15.47% |
| 21.0 | 1,407,799 | 19.46% | 19.55% | 17.74% | 24.85% | 18.70% | 17.21% | 17.52% | 17.13% |
| 23.0 | 460,467 | 15.03% | 14.77% | 12.98% | 23.30% | 12.62% | 14.19% | 12.34% | 13.53% |
| 24.0 | 97,050 | 24.61% | 22.05% | 18.58% | 35.07% | 15.79% | 16.69% | 14.90% | 15.76% |
| 25.0 | 328,950 | 30.65% | 29.72% | 25.55% | 46.49% | 26.51% | 25.91% | 23.13% | 24.76% |
| 26.0 | 324,955 | 24.36% | 22.72% | 21.87% | 30.41% | 21.53% | 21.67% | 19.74% | 20.85% |
| 27.0 | 938,280 | 14.85% | 13.92% | 12.17% | 19.91% | 12.22% | 12.54% | 11.72% | 12.22% |
| 28.0 | 2,286,135 | 18.51% | 16.84% | 15.71% | 22.20% | 17.11% | 15.53% | 15.77% | 15.46% |
| 29.0 | 446,237 | 21.32% | 15.89% | 14.41% | 32.11% | 15.03% | 15.13% | 13.96% | 14.43% |
| 3.0 | 2,244,487 | 13.46% | 12.88% | 11.19% | 18.49% | 28.75% | 14.10% | 25.99% | 11.84% |
| 30.0 | 504,239 | 30.79% | 27.32% | 25.79% | 39.53% | 26.62% | 26.92% | 26.20% | 26.98% |
| 31.0 | 567,664 | 22.47% | 20.95% | 20.82% | 32.69% | 18.12% | 18.17% | 16.49% | 17.40% |
| 32.0 | 199,313 | 62.33% | 58.28% | 52.70% | 95.22% | 48.14% | 46.05% | 46.53% | 44.95% |
| 33.0 | 715,923 | 19.99% | 19.12% | 17.23% | 34.73% | 16.92% | 16.62% | 14.62% | 15.58% |
| 34.0 | 348,056 | 18.76% | 15.46% | 15.43% | 34.16% | 13.65% | 14.91% | 13.53% | 14.08% |
| 35.0 | 372,532 | 21.54% | 21.41% | 19.12% | 34.96% | 19.17% | 19.82% | 17.85% | 19.02% |
| 36.0 | 1,118,769 | 17.40% | 16.71% | 14.89% | 22.45% | 15.22% | 15.06% | 14.05% | 14.60% |
| 37.0 | 1,004,680 | 13.79% | 14.33% | 13.06% | 19.62% | 11.25% | 11.84% | 10.80% | 11.44% |
| 38.0 | 822,272 | 15.94% | 17.10% | 14.80% | 22.67% | 13.57% | 12.86% | 12.82% | 12.05% |
| 39.0 | 1,264,470 | 23.61% | 20.61% | 19.44% | 24.37% | 20.56% | 19.22% | 19.39% | 19.30% |
| 4.0 | 1,202,433 | 17.69% | 15.77% | 14.72% | 20.95% | 13.44% | 14.38% | 13.27% | 14.13% |
| 40.0 | 2,459,972 | 19.73% | 20.44% | 18.83% | 23.71% | 19.73% | 18.57% | 18.78% | 18.57% |
| 41.0 | 557,258 | 15.42% | 14.59% | 13.38% | 23.67% | 14.35% | 13.93% | 13.26% | 13.26% |
| 43.0 | 1,942,829 | 15.13% | 15.13% | 14.19% | 21.97% | 15.93% | 14.42% | 14.62% | 14.15% |
| 44.0 | 4,072,089 | 15.52% | 14.75% | 13.35% | 20.05% | 38.26% | 19.01% | 35.35% | 15.26% |
| 45.0 | 4,086,142 | 14.92% | 14.46% | 12.85% | 17.51% | 27.25% | 15.19% | 25.01% | 13.72% |
| 46.0 | 962,050 | 20.71% | 16.94% | 15.70% | 29.03% | 16.61% | 15.45% | 14.17% | 15.21% |
| 47.0 | 521,748 | 17.50% | 15.78% | 14.10% | 26.85% | 14.24% | 14.18% | 12.86% | 13.53% |
| 48.0 | 1,763,520 | 20.66% | 17.92% | 16.52% | 25.69% | 21.58% | 16.66% | 19.85% | 16.14% |
| 49.0 | 3,703,172 | 12.91% | 12.29% | 11.13% | 15.67% | 23.82% | 12.83% | 21.22% | 10.86% |
| 5.0 | 1,026,157 | 13.85% | 15.39% | 13.81% | 23.15% | 12.76% | 12.72% | 11.75% | 12.48% |
| 50.0 | 581,223 | 18.96% | 16.95% | 15.73% | 31.21% | 16.52% | 16.18% | 15.10% | 15.59% |
| 51.0 | 2,042,705 | 12.39% | 13.01% | 10.98% | 17.05% | 11.60% | 11.13% | 12.47% | 11.07% |
| 53.0 | 1,096,063 | 15.78% | 16.57% | 14.06% | 18.55% | 11.55% | 11.93% | 11.92% | 11.78% |
| 54.0 | 910,937 | 24.93% | 23.46% | 21.07% | 33.06% | 20.90% | 20.39% | 20.05% | 20.69% |
| 6.0 | 1,466,806 | 15.64% | 14.99% | 13.13% | 18.93% | 12.54% | 12.98% | 12.20% | 12.21% |
| 7.0 | 513,229 | 14.20% | 13.18% | 11.56% | 19.46% | 11.33% | 13.49% | 11.30% | 12.66% |
| 8.0 | 1,566,244 | 13.10% | 12.43% | 10.58% | 15.05% | 11.40% | 10.59% | 12.20% | 10.60% |
| 9.0 | 1,902,066 | 20.99% | 18.63% | 16.18% | 21.13% | 22.25% | 16.46% | 19.78% | 16.31% |

#### Training zero-sales frequency - WAPE for every model

**Table 32. Favorita test error by training zero-sales frequency.** We grouped series by how often they sold nothing during training to see which models handle intermittent sales. Read across each row for a fair comparison within the same group. The observed-sales column gives the error denominator.

| Group | Observed sales | PCA | DT | RF | ADA | GB | HGB | XGB | LGB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25–75% | 6,513,049 | 23.76% | 20.35% | 18.62% | 33.19% | 17.31% | 16.63% | 16.04% | 16.13% |
| 75%+ | 12,604 | 671.86% | 389.50% | 402.64% | 1342.76% | 326.77% | 100.93% | 128.58% | 102.09% |
| <25% | 49,317,072 | 16.74% | 16.17% | 14.49% | 21.80% | 20.36% | 15.48% | 18.93% | 14.61% |

#### Where each model has difficulty

**Table 33. Favorita test concentration of forecast error.** Overall bias shows whether a model over- or underforecasts total sales. We pair each difficult group's WAPE with its share of all error so a large percentage on a small group does not dominate the diagnosis.

| Model | Overall bias | Low-volume WAPE | Low-volume error share | Highest-WAPE store | Store error share |
| --- | --- | --- | --- | --- | --- |
| PCA + Ridge | +4.69% | 232.99% | 4.83% | 32.0 (62.33%) | 1.26% |
| Decision Tree | +1.63% | 132.91% | 2.91% | 32.0 (58.28%) | 1.24% |
| Random Forest | +1.23% | 117.10% | 2.85% | 32.0 (52.70%) | 1.25% |
| AdaBoost | +3.52% | 327.43% | 5.13% | 32.0 (95.22%) | 1.45% |
| Gradient Boosting | -11.37% | 85.84% | 1.57% | 32.0 (48.14%) | 0.86% |
| Histogram Gradient Boosting | -2.04% | 53.76% | 1.26% | 32.0 (46.05%) | 1.05% |
| XGBoost | -8.04% | 57.63% | 1.14% | 32.0 (46.53%) | 0.89% |
| LightGBM L1 | -1.71% | 53.62% | 1.33% | 32.0 (44.95%) | 1.08% |

The percentage of all error helps put high group WAPE in context. A group with few sales can have high WAPE and still contribute little to the total miss. The calibration table shows which forecast ranges are systematically high or low.
