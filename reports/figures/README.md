# Figure gallery

These are the seven main figures and eight appendix figures in the [submission report](../final_report.md). Open any image for its full resolution. WAPE is measured at the product/store/day level in M5 and the family/store/day level in Favorita. The daily totals in Figures 4 and 6 are for reading trends.

## Figure 1 · M5 sales patterns

![M5 weekday averages and monthly sales](m5_eda.png)

We checked how sales differ by weekday and month before fitting. The weekday variation supports calendar inputs. Changing sales levels support using rolling averages alongside individual past days.

## Figure 2 · Favorita sales patterns

![Favorita weekday averages and monthly sales](favorita_eda.png)

We repeated the same training plots on Favorita to check whether shared calendar features made sense. The scale reflects the larger, family-level sales totals.

## Figure 3 · M5 model error and training time

![M5 validation and test WAPE for eight models and their fitting times](m5_comparison.png)

We plot error and fitting time together because several models had similar WAPE but different runtimes. Histogram Gradient Boosting came within 0.02 percentage points of LightGBM on test and fitted faster in this run.

## Figure 4 · M5 forecast versus recorded sales

![M5 daily forecast and recorded sales in validation and test](m5_predictions.png)

Daily totals expose trends and busy days the model missed. LightGBM forecast about 7,406 units on the largest recorded test day, when 11,647 sold.

## Figure 5 · Favorita model error and training time

![Favorita validation and test WAPE for eight models and their fitting times](favorita_comparison.png)

LightGBM and Random Forest had close validation WAPE. The figure shows the higher fitting time of Random Forest, which had the lower measured stocking cost.

## Figure 6 · Favorita forecast versus recorded sales

![Favorita daily forecast and recorded sales in validation and test](favorita_predictions.png)

The forecast broadly tracks the sales level and still falls short on peak days. This is visible even though aggregate test bias was only -1.71%.

## Figure 7 · Does M5 repeat?

![Sales occurrence compared with sales 14 days earlier, plus error and observation shares by units sold](m5_repetition.png)

Past sales help estimate whether a sale will happen. High-sales days occupy few rows and contribute much more error than their frequency suggests. [Full audit](../m5_repetition.md)

## Favorita validation matrices

These comparison matrices use the Favorita validation split. Each row is a model and each cell shows its measured value. Greener cells indicate a lower, better value within that column. Prediction time is measured on the same validation batch for every model. Since this is a sales-forecasting task, these regression comparison matrices are more suitable than a confusion matrix, which is used for classification.

### Model efficiency

![Favorita validation efficiency matrix comparing training time, prediction time, and saved model size](favorita_efficiency_matrix.svg)

This matrix compares the three computing costs requested in the project rubric: training time, prediction time, and saved model size.

### Forecast performance

![Favorita validation performance matrix comparing WAPE and stocking cost](favorita_accuracy_matrix.svg)

This matrix puts forecast error (WAPE) beside stocking cost (NSC). Lower values are better in both columns.

### Accuracy and computing trade-off

![Favorita validation matrix comparing forecast accuracy and computing costs](favorita_tradeoff_matrix.svg)

This view puts accuracy and computing requirements together so the models' trade-offs can be compared at a glance.

## Appendix · Every model on both datasets

Each figure groups four models. The same days appear in both groups for each dataset and split.

### Figure A1 · Walmart M5 validation, group 1

![Walmart M5 validation daily totals, group 1](m5_validation_all_models_1.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2015-12-06, the highest recorded day in this validation window, 1 of the 4 models forecast less than the 8,642 units recorded. Random Forest was closest on that day at 8,743 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A2 · Walmart M5 validation, group 2

![Walmart M5 validation daily totals, group 2](m5_validation_all_models_2.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2015-12-06, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 8,642 units recorded. XGBoost was closest on that day at 7,418 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A3 · Walmart M5 test, group 1

![Walmart M5 test daily totals, group 1](m5_test_all_models_1.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2016-03-26, the highest recorded day in this test window, 4 of the 4 models forecast less than the 11,647 units recorded. Decision Tree was closest on that day at 9,549 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A4 · Walmart M5 test, group 2

![Walmart M5 test daily totals, group 2](m5_test_all_models_2.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2016-03-26, the highest recorded day in this test window, 4 of the 4 models forecast less than the 11,647 units recorded. Gradient Boosting was closest on that day at 7,807 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A5 · Favorita validation, group 1

![Favorita validation daily totals, group 1](favorita_validation_all_models_1.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2017-02-05, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 459,714 units recorded. Decision Tree was closest on that day at 447,387 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A6 · Favorita validation, group 2

![Favorita validation daily totals, group 2](favorita_validation_all_models_2.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2017-02-05, the highest recorded day in this validation window, 4 of the 4 models forecast less than the 459,714 units recorded. LightGBM L1 was closest on that day at 380,300 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A7 · Favorita test, group 1

![Favorita test daily totals, group 1](favorita_test_all_models_1.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2017-04-01, the highest recorded day in this test window, 4 of the 4 models forecast less than the 562,706 units recorded. Decision Tree was closest on that day at 440,075 units. This is a comparison of daily totals. The tables score errors on individual sales rows.

### Figure A8 · Favorita test, group 2

![Favorita test daily totals, group 2](favorita_test_all_models_2.png)

Plotting these models on the same dates shows how they respond to daily peaks. On 2017-04-01, the highest recorded day in this test window, 4 of the 4 models forecast less than the 562,706 units recorded. LightGBM L1 was closest on that day at 438,521 units. This is a comparison of daily totals. The tables score errors on individual sales rows.
