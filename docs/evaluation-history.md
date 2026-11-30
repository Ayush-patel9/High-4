# Evaluation history

The assignment designates the last 10% of dates as test. High-4 has one chronological test window for each dataset. The project separates fitting and validation from test scoring. Every forecast uses sales that were available at least 14 days beforehand. The shared eight-model comparison is the submission result.

| Recorded run | Dates scored | Setting | Evidence |
| --- | --- | --- | --- |
| M5 reference check | Jan 9-Jun 19, 2016 | Saved 21-feature LightGBM, fitted on the available training rows | [Reference run](../reports/m5_reference_split_evaluation.md) · [Commit](https://github.com/Ayush-patel9/High-4/commit/ad636ca) |
| Favorita transfer check | Feb 28-Aug 15, 2017 | M5 recipe refitted with 21 features on Favorita training rows | [Transfer run](../reports/retail_transfer_check.md) · [Commit](https://github.com/Ayush-patel9/High-4/commit/723fb2a) |
| Earlier Favorita model suite | Feb 28-Aug 15, 2017 | Eight configurations with 21 predictors and the 250,000-row fitting cap | [Earlier suite](../reports/favorita_model_suite_test.md) · [Commit](https://github.com/Ayush-patel9/High-4/commit/26fafbc) |
| Final common comparison | Same designated dates on both panels | Eight fixed configurations, 17 shared predictors, common fitting cap and fixed stock rules | [Final report](../reports/final_report.md) · [Results](../reports/final_comparison.json) · [Commit](https://github.com/Ayush-patel9/High-4/commit/fb9036a) |

The earlier run files already record scores on the same date ranges. The final run uses a separate, shared configuration and reports those dates under that configuration. Its fitting and quantity rules do not search test scores. These records support distinguishing one designated window per dataset from the number of configurations whose scores were recorded on it.

[Result verification](../reports/result_verification.json) checks saved values and model artifacts. [The later repetition audit](../reports/m5_repetition.md) uses M5 development validation only. The Round 3 ensemble's 63.41% is also a development validation score. [Earlier ensemble report](../reports/m5_ensemble_results.md)
