# How Many Should We Stock?

Problem ID 3 · Team High-4 · November 30, 2026

[GitHub repository: github.com/Ayush-patel9/High-4](https://github.com/Ayush-patel9/High-4)

## Team members

**Table. Team roster.** This identifies the four project contributors and their university roll numbers for the submission.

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

## 3. Column availability audit

The complete original column sets are classified below. The final comparison uses only lagged target history and deterministic calendar values. Excluded source columns are documented to prevent accidental future use.

**Table. Which information was available 14 days ahead.** We audited the original columns before building predictors so the model could be used at the decision date. The last column explains which fields support grouping, which become lagged inputs, and which were excluded because their future values were unavailable or unverified.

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

**Table. The final shared predictors.** We list the exact inputs and date windows so the reader can reproduce a forecast and verify its cutoff. Short and long averages let the model respond to recent changes and stable sales levels. The observed-day count distinguishes missing history from days of zero sales.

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

**Table. The eight model configurations.** We compared a linear approach, individual and averaged trees, and several kinds of boosting on the same fitting records. Read the second column to see the purpose and settings of each configuration. This design limits differences in the comparison to model choices under a common data budget.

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
