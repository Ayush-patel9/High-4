# How Many Should We Stock?

Problem ID 3 · Team High-4 · November 30, 2026

[GitHub repository: github.com/Ayush-patel9/High-4](https://github.com/Ayush-patel9/High-4)

## Abstract

At the end of each day, a retailer needs to decide how much stock to have available fourteen days later. We built a pipeline that produces a sales forecast and a stocking quantity for each series and day. We compared eight model configurations and three simple baselines on two daily panels: Walmart M5 product-level sales and Favorita store-level sales by product family. The common comparison holds the predictors, training budget and evaluation rules fixed so we can judge what each model adds.

LightGBM had the lowest validation WAPE among the eight models on both panels. In the reported test periods, its WAPE was 60.38% on M5 and 14.81% on Favorita. Random Forest had the lowest continuous stocking cost among the eight on both panels. Both test periods had already been viewed during project diagnostics, so these are descriptive results. The project did not meet the brief's instruction to use the test window only once.

## 1. Problem and outputs

For series s and target day t, output a nonnegative point forecast y_hat and a stock quantity q. The decision is made at the end of t-14. The mandatory fair cost comparator is q=y_hat. We also emit a fixed nearest-integer quantity for M5 and retain continuous quantities in Favorita's native fractional sales units. These are single-period inventory decisions; replenishment lead times, carryover, shelf life and inventory constraints are outside the observed data. Observed sales may underestimate latent demand during stockouts.

## 2. Data scope, provenance and cleaning

Both sources use daily (1D) Parquet files from AutoGluon FEV. M5 is restricted to California FOODS_3, four stores and dates from January 1, 2012. It contains 823 products, 3,292 product/store series and 4,548,856 observations. Favorita uses 632 of 1,579 store/family series, selected by the smallest SHA256(id) values, rounded to 40% of series, retaining each complete timeline. This contains 1,066,816 of 2,665,352 daily rows. Sampling series is deterministic and does not randomly divide time. We started with M5 because it provides a large, daily panel at the product and store level requested in the brief. We added Favorita to find out whether the same method could learn on a second retail panel. It measures a broader product family at each store, so each row answers a different stocking question. Selecting complete series gave us a manageable, repeatable panel and kept each series' history intact.

Source file hashes are verified before fitting. The M5 source is pinned to Hugging Face revision c1ac4ab07c90fed2da7c54d320ee9ded72a74dfe, m5/1D/train-00000-of-00001.parquet. Favorita uses favorita_stores/1D/train-00000-of-00001.parquet with checksum 67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b. M5 checksum is 69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599.

The final data guards reject duplicate series/date keys, null/nonfinite/negative labels and misaligned date/target arrays. Recorded zeros and genuine spikes are retained. M5's development audit found no missing labels or gaps inside observed series spans. Absent history remains missing, rather than becoming fabricated zero demand. Model matrices use a fixed -1 sentinel for unavailable history, with no fitted whole-dataset imputation. This sentinel is distinct from valid nonnegative sales features. PCA's imputer, scaler and PCA fit only the training sample; the common matrix already replaces unavailable history with the sentinel. Fractional Favorita sales are preserved throughout metrics. Its cost quantities are sales-unit equivalents, not indivisible SKU stock counts.

### Fitting-period exploration

| Panel | Rows | Mean sales | Zero rows | 99th percentile | Maximum |
| --- | --- | --- | --- | --- | --- |
| m5 | 3,831,588 | 2.81 | 44.82% | 31.00 | 763.00 |
| favorita | 925,248 | 375.25 | 24.99% | 5520.79 | 124717.00 |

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

## 7. Metrics and stock policy

WAPE = sum(abs(y-y_hat))/sum(y), calculated across eligible series/day rows. It is not an average of per-series percentages and not one minus classification accuracy. MAE is the numerator divided by row count. A zero-sales group keeps its error totals but has undefined WAPE, displayed as a dash. Aggregate daily plots sum predictions for readability; their cancellation does not change the primary row-level metric.

Shortage = sum(max(y-q,0)); excess = sum(max(q-y,0)). NSC = (2*shortage+excess)/sum(y), with shortage cost 2 and excess cost 1. These weights and observed-sales normalization are explicit project assumptions because the brief names NSC without a formula or weights. They are not a universal mandated definition. NSC is nonnegative, can exceed one, and is not an accuracy percentage. Under the assumed one-period cost the optimal conditional quantile is 2/(2+1)=2/3, not an NSC target of 2/3.

Every final model reports continuous q=y_hat. M5 also reports fixed nearest-integer q=floor(max(y_hat,0)+0.5); no margin or rounding is selected using test scores. Favorita reports continuous quantities because sales include fractional units and the target aggregates families. The earlier M5 quantile and safety-margin policies were calibrated on development windows only and remain distinct experiments. They cannot be transferred to another model's predictions without development calibration.

## 8. Three systematic analyses

Data and prediction visualization compares daily actual/predicted totals, sales-zero frequency, mean demand and ten forecast calibration bins for every model on both validation and test. The plots reveal trend mismatch and calibration while the report preserves series/day error. Calibration compares mean forecast with mean actual sales in equally sized bins sorted by forecasts. It helps detect bias at different forecast levels.

Efficiency analysis records fit seconds, prediction seconds and serialized model bytes for all eight models on the same matrix within each dataset. Timings are machine-specific and predictions include both validation/test workloads separately. Fit time is counted once; it is not summed across partitions. The accuracy/compute trade-off should be assessed within each dataset and sample budget.

Error analysis groups forecasts by store, training-volume tercile and training zero-sales frequency. Every group reports actual sales, absolute error, error share, WAPE and bias. Cohorts are fitted from training history only. Group percentages with tiny actual-sales denominators can be large while contributing little to total error. Store and volume/sparsity segments are reconciled against the ungrouped totals in automated checks.

## 9. Evaluation history and limitations

The first M5 test evaluation used the frozen reference after the development experiments. The Favorita transfer test was subsequently inspected, followed by its model-family comparison. The final common recipe is fixed without a test search, but these periods cannot become untouched again. Winner labels in the final table describe observed scores and are not a new selection protocol or evidence of an independent deployment gain. Future optimization would require new temporal data or a separately reserved future evaluation.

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

### Favorita, fixed 40% series scope

Training-fitted PCA retains 7 of 17 components, explaining 95.45% of the standardized training variance. This criterion is unsupervised and does not guarantee improved forecast accuracy.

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

## 12. Conclusion

The 14-day history contains useful forecasting signal in both retail panels. Under the common recipe, LightGBM led the eight models on validation WAPE. Its reported M5 test WAPE was 60.38%, versus 65.14% for the 28-day moving average. On Favorita it scored 14.81%, versus 19.11% for seasonal naive, the stronger simple baseline there. These comparisons improve on the baselines within each dataset. The sales targets differ in granularity, so the two percentages answer different questions.

The forecast and the stock decision should be assessed separately. On M5, Random Forest's continuous NSC of 0.9646 beat LightGBM's 1.0248 despite higher WAPE. On Favorita the same comparison was 0.2197 versus 0.2306. The doubled shortage cost favors a different balance of errors. Our whole-unit policy for M5 tests a fixed rounding rule and keeps the continuous comparator visible. A retailer would first confirm the cost weights and evaluate any tuned policy on a new future window.

The final results are reproducible comparisons on known periods. The main remaining evaluation gap is a genuinely untouched future window for both datasets. Missing stock status also means our forecast is for recorded sales. We cannot infer how much customers would have bought if all shelves had been full.

## Links and references

- [High-4 GitHub repository and reproduction commands](https://github.com/Ayush-patel9/High-4)
- [Assignment brief](https://github.com/Ayush-patel9/High-4/blob/main/Topic3_Retail_Stock_Planning.pdf)
- [Dashboard files and run instructions](https://github.com/Ayush-patel9/High-4#run-the-interface)
- [Machine-readable comparison](https://github.com/Ayush-patel9/High-4/blob/main/reports/final_comparison.json) · [Independent verification](https://github.com/Ayush-patel9/High-4/blob/main/reports/result_verification.json)
- [Forecast and stock quantity archive and schema](https://github.com/Ayush-patel9/High-4/tree/main/results) · [Fitted model archives](https://github.com/Ayush-patel9/High-4/tree/main/models/final)
- [All earlier experiment configurations and evidence](https://github.com/Ayush-patel9/High-4/blob/main/reports/experiments.md)
- [AutoGluon FEV source collection](https://huggingface.co/datasets/autogluon/fev_datasets) · [M5 organizer resources](https://github.com/Mcompetitions/M5-methods)
- [WAPE interpretation](https://robjhyndman.com/hyndsight/wape.html) · [Stocking cost and the newsvendor quantile](https://ocw.mit.edu/courses/15-772j-d-lab-supply-chains-fall-2014/6952be57b43aa185119c6f114908bcc5_MIT15_772JF14_Newsboy.pdf)

## Archive. How the original M5 experiment evolved

### Why we started with M5

We picked the California FOODS_3 subset because it matches the brief's individual product and store decision and gives us 4.55 million daily records. We first built a clean baseline we could explain. The 28-day moving average uses sales through t-14 and forecast 2.06 units per product and store per day on the latest 42-day development block. Actual sales averaged 1.94 units. Its WAPE was 74.60%, based on the absolute error of each product/store/day forecast. Matching the overall average alone can hide large errors on individual rows.

### What improved and what did not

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

The latest block had 138,054 rows and 267,839 units sold. Just under 52% of rows had zero sales. The reference missed by about 1.25 units per row on average, which is substantial next to mean sales of 1.94 units. Positive-sales days contributed about 80% of error. Days with ten or more units were about 4% of rows but over a quarter of error. A simple rule for zeros therefore would have addressed only one piece of the problem. The 14-day cutoff also limits how quickly the forecast can react to demand changes, and usable future price, promotion and stock signals were unavailable. [Forecast accuracy audit](https://github.com/Ayush-patel9/High-4/blob/main/reports/forecast_accuracy_analysis.md)

### Why we stopped treating the M5-only recipe as the final comparison

M5 stayed in the submission. We archived its specialized 21-feature and ensemble runs because we wanted to compare the same eight models and inputs on two different retail problems. Favorita was a check that the method could learn outside M5. Its larger store-family totals and fewer zero-sales rows make its WAPE a different measurement problem. The smaller percentage does not establish a better model at the SKU level.

### What the stock policy experiment changed

The first policy trials rounded both the safety margin and the quantile forecast upward. That reduced shortage but added excess on sparse days because a small positive quantity became one unit. The team compared scaling and rounding on two earlier development windows. The nearest-integer quantile policy reached 1.01246 NSC on the latest block, versus 1.13332 for upward rounding and 1.07245 for the continuous point forecast. This illustrates why the quantity rule matters after fitting, and why a policy calibrated for one model should not automatically be applied to another. The shared two-dataset tables use the fixed policies described in Section 7. [Historical policy audit](https://github.com/Ayush-patel9/High-4/blob/main/reports/forecast_accuracy_analysis.md)

The earlier frozen M5 LightGBM was evaluated separately at 60.06% test WAPE. Round 3's 63.41% is a development result. Its richer feature recipe and six-fold selection distinguish it from the final shared LightGBM, and the later folds were added after seeing earlier development results. Round 3 has no final test score. Keeping these runs separate makes it possible to explain the project history without implying that any one result meets all three goals of lower forecast error, lower stock cost and a fresh holdout result. [Fixed-reference evaluation](https://github.com/Ayush-patel9/High-4/blob/main/reports/m5_reference_split_evaluation.md) · [Favorita transfer check](https://github.com/Ayush-patel9/High-4/blob/main/reports/retail_transfer_check.md)
