# High-4 · Retail stock planning

High-4 forecasts the units a store will sell on a given day and estimates how much stock to have ready. The forecast uses information available **14 days before that day**. We evaluated eight models and three baselines on Walmart M5 and Favorita Stores, then wired the fitted LightGBM models into a live forecast form.

**PID 3 · Team High-4**

[Hosted dashboard](https://high4-vercel.vercel.app/) · [Submission PDF](reports/3_High-4.pdf) · [Full report](reports/final_report.md) · [Figure gallery](reports/figures/README.md) · [Live forecast setup](#run-a-live-forecast) · [Vercel deployment](docs/deploy-vercel.md)

## Results at a glance

| Dataset | Prediction level | LightGBM test WAPE | Strongest simple test baseline | Lowest test stocking cost among the eight models |
| --- | --- | ---: | --- | --- |
| Walmart M5 | One product at one store | **60.38%** | 28-day moving average, 65.14% | Random Forest, 0.9646 NSC |
| Favorita Stores | One product family at one store | **14.81%** | Sales from two weeks earlier, 19.11% | Random Forest, 0.2197 NSC |

Lower is better for both metrics. WAPE adds the absolute error on each row and divides it by total sales. Normalized stocking cost (NSC) counts each short unit twice and each leftover unit once, then divides by units sold. The table compares stocking the point forecast, and the report also gives results for whole-unit M5 quantities.

On earlier M5 development validation, **Round 3 scored 63.41% WAPE**. It has its own feature and fitting setup. The [repetition audit](reports/m5_repetition.md) explains why errors remained high at the daily product level. Only **15.1%** of days with positive sales repeated the exact quantity from 14 days earlier. Days with at least ten units made up **4.0% of rows** and **26.6% of reference error**.

The [evaluation history](docs/evaluation-history.md) distinguishes the final shared comparison from separate scores recorded on the same dates. Forecasts use the fixed 14-day cutoff and fitting is done on training data.

<details>
<summary>See all eight models</summary>

<!-- GENERATED RESULTS START -->
## Measured model comparison

Same 17 predictors and 250,000 shared fitting rows per dataset. These known-period scores are descriptive.

| Model | M5 validation | M5 test | Favorita validation | Favorita test |
| --- | --- | --- | --- | --- |
| PCA + Ridge | 76.25% | 65.34% | 21.79% | 17.71% |
| Decision Tree | 76.12% | 65.07% | 16.93% | 16.74% |
| Random Forest | 74.45% | 63.35% | 15.45% | 15.06% |
| AdaBoost | 82.80% | 68.39% | 24.77% | 23.43% |
| Gradient Boosting | 72.94% | 64.31% | 21.57% | 20.07% |
| Histogram Gradient Boosting | 66.47% | 60.40% | 16.00% | 15.63% |
| XGBoost | 68.32% | 61.85% | 18.79% | 18.61% |
| LightGBM L1 | 66.15% | 60.38% | 15.38% | 14.81% |

<!-- GENERATED RESULTS END -->

</details>

## Run the interface

Open `dashboard/index.html` from your checkout to browse saved results. Pick a dataset, period and model to inspect sales curves, stocking costs, errors and runtimes. [Dashboard files](dashboard/)

## Run a live forecast

With Python 3.12, run these commands from the repository root:

```sh
python -m pip install -r requirements-live.txt
python scripts/serve_dashboard.py
```

Open [Live forecast](http://127.0.0.1:8765/dashboard/forecast.html). Choose Walmart for an individual product or Favorita for a product family. Set a target date and paste or upload one line per day, such as `2026-11-16,7`. **Use example sales** fills the form with sample inputs.

Enter sales for one series at one store. Include the latest 56 days through the displayed cutoff when possible. Enter `0` for known zero sales and omit days with missing records. The service uses the saved model to return estimated sales and a stock quantity. Walmart quantities round to a whole unit, while Favorita keeps fractional sales units.

## Data and evaluation

| Dataset | Selected rows | Test window | Eligible test rows |
| --- | ---: | --- | ---: |
| M5 California `FOODS_3`, 823 products and four stores | 4,548,856 | Jan 9-Jun 19, 2016 (163 days) | 535,781 |
| Favorita, 632 complete family/store series | 1,066,816 | Feb 28-Aug 15, 2017 (169 days) | 106,808 |

Both panels come from the daily AutoGluon FEV configurations. The shared comparison uses the same 17 sales history and calendar inputs and the same 250,000-row fitting budget per dataset. M5 excludes 702 test rows across five series that lacked development history. Favorita has no exclusions. Family-level sales in Favorita and individual-product sales in M5 are different forecasting targets. [Assignment brief](Topic3_Retail_Stock_Planning.pdf) · [Data source](https://huggingface.co/datasets/autogluon/fev_datasets) · [Evaluation protocol](reports/evaluation_protocol.md)

## Repository guide

| Path | What lives there |
| --- | --- |
| [docs/](docs/) | Reproduction, evaluation history and Vercel deployment |
| [reports/](reports/README.md) | Submission report, experiment records, source notes and figures |
| [dashboard/](dashboard/) | Saved-result charts and the live forecast form |
| [scripts/](scripts/) | Data preparation, training, scoring, report generation and the local server |
| [tests/](tests/) | Checks for cutoff behavior, metrics, artifacts and dashboard controls |
| [models/](models/) | Frozen M5 reference and fitted models for the final comparison |
| [results/](results/README.md) | Published forecasts, stock quantities and archive hashes |

To rebuild the PDF, replicate the development audit or rerun the final models, start with the [reproduction guide](docs/reproduce.md). For full-precision values, use the [results JSON](reports/final_comparison.json) and [verification summary](reports/result_verification.json).
