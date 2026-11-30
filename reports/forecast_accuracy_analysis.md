# Forecast accuracy and stocking cost audit

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


## Findings

The reported reference WAPE is reproducible. Reloading the frozen 220-tree model, rebuilding its features from development sales and summing errors independently reproduces 64.64393439057253% on the latest 138,054 rows. The audit found zero mismatches in the 14-, 28- and 364-day lags and zero mismatches in independently rebuilt 28-day means. Maximum rolling-mean roundoff was 0.00000327 units.

Two implementation weaknesses were found and addressed. Windows CRLF conversion breaks the saved LightGBM text-model tree offsets, so loading now normalizes newlines and Git attributes preserve LF for model text. The operational policy search previously considered ceiling-rounded quantities only. It now compares floor, nearest and ceiling rules, a fixed scaled-point grid and quantile policies on earlier development windows.

The metric identity checks passed for the reference, forest, cross-store, four ensemble reports and the common algorithm benchmark. Log-target ensemble members correctly apply expm1 after prediction. No target-scale inversion error was found in those paths. The ensemble's row-level predictions and full fitting runs were not independently reproduced in this audit; its reported aggregate metric identities were checked.

Detailed reproducible numbers are in [the audit JSON](m5_accuracy_audit.json). The real final holdout was excluded from all audit runs.

## Interpreting WAPE at the required grain

WAPE = sum(abs(y_hat - y)) / sum(y). For the latest block, there are 267,839 observed units across 138,054 product-store-days. Mean sales are 1.9401 units and the reference MAE is 1.2542 units per row. Their ratio is 64.64%.

A 10% WAPE would require MAE below 0.1940 units per product-store-day in this block. That is an ambitious target for sparse, variable daily counts. It is not an industry-independent acceptance threshold.

The same forecasts produce different percentages after aggregation.

| Scoring grain | Reference WAPE | Moving-average WAPE |
| --- | ---: | ---: |
| Product-store-day, required primary score | 64.64% | 74.60% |
| Each series' total over the 42-day block | 28.77% | 24.72% |
| Store-day totals | 21.75% | 16.86% |
| All-store daily totals | 21.64% | 15.83% |

Aggregation permits opposite errors to cancel. The moving average can therefore be better on daily totals while worse on individual rows. The required product-store-day score must stay primary.

The [Hyndman discussion of WAPE](https://robjhyndman.com/hyndsight/wape.html) defines this ratio, explains its relation to absolute error and notes that minimizing it targets conditional medians. It also explains why WAPE comparisons across changing seasonal/trending distributions require care.

## What makes these observations difficult

A [follow-up repetition audit](m5_repetition.md) checks whether sales recur 14 days later and shows which sales days contribute most to the error.

The latest block has 51.86% zero-sales rows and median sales zero. Its target standard deviation is 4.8538 units, substantially above its mean. Outcomes are highly variable and heterogeneous.

| Actual units on a row | Rows | Share of reference absolute error |
| --- | ---: | ---: |
| Zero | 71,597 | 20.09% |
| One | 23,308 | 9.18% |
| Two to four | 27,729 | 25.08% |
| Five to nine | 9,881 | 19.09% |
| Ten or more | 5,539 | 26.56% |

Zeros are an important part of the problem, but about 80% of absolute error occurs on positive-sales rows. The highest-sales days comprise about 4% of rows and over a quarter of absolute error. These observed-target buckets are used for post-prediction diagnosis only.

A distributional illustration shows why a universal 10% target is misleading. If daily sales were Poisson with a perfectly known conditional mean of two units, the optimal median forecast is two and expected WAPE is about 54.13%. With mean 25 the corresponding value is about 15.90%, and with mean 100 about 7.97%. These are calculations under an assumed count distribution. They are not an empirical lower bound for M5 and do not establish the best attainable score on this subset.

The feature policy restricts sales to t-14 and earlier. Recorded prices, unverified promotion plans and stockout status are excluded. That preserves the brief's information rule but leaves demand drivers unobserved. Observed sales also cannot identify demand hidden by stockouts.

## Model quality and remaining limitations

The full-data reference improves over the moving-average baseline by about 13.35% in relative WAPE. The merged round 3 ensemble reports 63.41% on the latest block and improves each of six earlier folds. Those results support useful predictive signal. They do not establish optimal accuracy.

The common algorithm benchmarks use only 50,000 training observations per origin and numeric calendar features. Their sampled LightGBM reaches 66.14% latest WAPE, while the reference fitted on 3,831,588 rows reaches 64.64%. Training-budget differences explain part of the comparison and should remain explicit.

The reference underforecasts total latest-block units by 20.56%. L1 regression estimates medians, which can be lower than means in skewed demand distributions. This helps row-wise absolute error but can hurt aggregate planning and inventory decisions. It remains a substantive modelling limitation.

The latest block has already influenced feature and experiment choices. This audit adds development evidence, and no independent generalization claim follows. This audit used development data. The [evaluation history](../docs/evaluation-history.md) lists the separate runs that later scored the designated test dates.

## Meaning of optimal NSC

Under the project convention,

~~~text
NSC = (2 * short units + excess units) / observed units sold
~~~

NSC is nonnegative and is not bounded above by one. Zero is the clairvoyant minimum obtained by setting q equal to every realized sale. With uncertainty at t-14, the achievable minimum generally remains positive and depends on the conditional sales distribution.

The expected-cost-optimal quantity is the conditional quantile at c_u/(c_u+c_o). Here that is 2/3. For integer quantities, choose the smallest integer whose conditional cumulative probability reaches that level. The fraction 2/3 is a quantile level, not an optimal NSC value. The [MIT newsvendor lecture](https://ocw.mit.edu/courses/15-772j-d-lab-supply-chains-fall-2014/6952be57b43aa185119c6f114908bcc5_MIT15_772JF14_Newsboy.pdf) derives the cost trade-off.

There is no universal acceptable NSC threshold. An empty-stock policy has NSC 2 under the current weights, while arbitrary overstock can make the score arbitrarily large. The costs are explicit project assumptions. Other weights can change policy rankings.

## Earlier-window policy calibration

The existing reference and quantile models were refitted using the original parameters and cutoffs on April 4 to May 15 and August 8 to September 18, 2015. Training labels stop on March 21 and July 25. The reproduced reference WAPEs are 64.8705% and 59.4917%, matching the committed reports.

Point-policy scaling/offsets and quantile rounding were selected on the earlier windows. They were then applied unchanged to the latest block.

| Policy | Earlier pooled NSC | Latest-block NSC |
| --- | ---: | ---: |
| Original continuous point forecast | 1.0323 | 1.07245 |
| Original ceiling margin of 0.25 | 1.0300 | 1.11523 |
| Original quantile rounded upward | 1.0347 | 1.13332 |
| Calibrated floor(1.2 * point + 0.75) | 0.96758 | 1.01952 |
| Quantile with nearest-integer rounding | **0.95169** | **1.01246** |

The rounding selection function uses earlier pooled costs only; the selected nearest-integer rule is reported unchanged on the latest block. The policy family was investigated during development, including diagnosis of the latest results. It produces 74,571 shortage units and 122,034 excess units there, with total weighted cost 271,176. That is 10.66% less than the original upward-rounded quantile's cost and 5.59% less than stocking the continuous reference forecast.

Rounding upward can turn many very small positive model outputs into one unit, adding excess on sparse days. Ceiling is a conservative convention, and is not cost-optimal by definition. The revised trainer selects among integer policies using earlier-window costs, preserves the legacy policy comparisons, and records the selected operational policy separately.

The calibrated quantile is the best of these tested development policies under the adopted costs. Its NSC 1.01246 is not a proof of global optimality. Policy families were investigated during development, and the latest block remains development data.

## Reproduce the audit

Use the pinned requirements and existing development-only partitions.

~~~sh
python scripts/audit_m5_accuracy.py --output-dir models/m5_accuracy_audit_reproduced --refit-earlier-origins --calibrate-quantile
python -m unittest discover -s tests -v
node tests/dashboard_benchmarks.test.cjs
~~~

The committed audit combines a reference/point-policy run and a quantile-rounding run on the same origins. Both reproduced the identical latest reference metrics. The combined command performs both calibrations together. No test partition is read.

The regression checks cover CRLF model loading, aggregation cancellation, integer policy comparison and the complete synthetic training/export entry point. The [final report](final_report.md) records the shared model configurations and stock policies.
