<!-- m5_eda -->
**Figure 1. M5 training sales by weekday and month.** The weekday chart compares typical sales at the same point in the shopping week. Sunday averages 3.49 units, versus 2.39 on Wednesday, which gives the model a reason to use weekday and past weeks. The monthly chart shows how the average level changes across the fitting period. Recent and longer rolling means give the models two ways to track that level. These are observed patterns and can also reflect a changing product mix.

<!-- favorita_eda -->
**Figure 2. Favorita training sales by weekday and month.** We used the same plots to check whether the calendar inputs made sense in a different retail panel. Sunday averages 489.93 family sales units, versus 296.15 on Thursday. The month-to-month changes suggest that one fixed series average will lose useful information. The much larger scale is consistent with a row combining an entire product family.

<!-- m5_comparison -->
**Figure 3. M5 accuracy and fitting time.** The bars show each model's validation and test WAPE. The scatter shows what a lower test error cost in fit time on this run. LightGBM recorded 60.38% test WAPE at {lightgbm_fit:.2f} seconds. Histogram Gradient Boosting was within 0.02 percentage points at {hist_fit:.2f} seconds, although its test prediction time was longer. The two are effectively close on forecast error here. Random Forest gives up some WAPE and lowers stocking cost.

<!-- m5_predictions -->
**Figure 4. M5 daily totals for the validation-leading model.** Adding up the day's series helps readers spot broad swings and sustained underforecasting. On the largest observed test day, March 26, 2016, sales were 11,647 units and LightGBM forecast about 7,406. It underforecast total test sales by 23.82%. The figure helps explain the high shortage cost. WAPE still measures each product and store separately.

<!-- favorita_comparison -->
**Figure 5. Favorita accuracy and fitting time.** The bars show that LightGBM and Random Forest were close in validation WAPE. The scatter shows a wider difference in fitting time: {lightgbm_fit:.2f} seconds for LightGBM and {forest_fit:.2f} seconds for Random Forest. Forest had the lower stocking cost. When compute or forecast accuracy matters, LightGBM is the better fit in this comparison. When shortage is weighted twice as much as excess, the forest's different quantity balance matters.

<!-- favorita_predictions -->
**Figure 6. Favorita daily totals for the validation-leading model.** The line chart shows whether the model follows the scale of daily sales and where peaks escape it. On the largest observed test day, April 1, 2017, actual sales were about 562,706 family sales units and LightGBM forecast about 438,521. Across test, the net bias was only -1.71%, so a small overall bias can still hide a large shortfall on a peak day.

<!-- end_matter -->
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
