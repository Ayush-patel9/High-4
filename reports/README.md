# Reports and evidence

Start with the [submission PDF](3_High-4.pdf), the [same report in Markdown](final_report.md), and the [figure gallery](figures/README.md). The final tables use the shared 17-predictor setup. Earlier results use the settings and periods documented in their own records.

## Submission and verification

| File | What it answers |
| --- | --- |
| [Evaluation protocol](evaluation_protocol.md) | What was fitted, scored and available 14 days in advance? |
| [Evaluation history](../docs/evaluation-history.md) | Which configurations previously reported results on the same dates? |
| [Final results JSON](final_comparison.json) | Where are full-precision model scores, sizes, timings and segment totals? |
| [Verification summary](result_verification.json) | Which archived scores and model artifacts were checked? |
| [Data profile](data_profile.json) | How many observations, zero sales and unusual values were in the fitting periods? |
| [Saved forecast and model artifacts](../results/README.md) | Which files contain the forecasts and stock quantities? |

## M5 development and diagnosis

- [Dataset shortlist](Retail%20stock%20planning%20datasets.md) and [M5 data audit](m5_data_audit.md) explain the dataset choice and cleaning.
- [Repetition and error concentration](m5_repetition.md), [forecast and stocking audit](forecast_accuracy_analysis.md) and [reference validation diagnostics](m5_validation_diagnostics.md) explain the remaining forecast error and what rounding changed.
- [Weighted ensembles](m5_ensemble_results.md), [three-origin benchmark](m5_benchmark_results.md), [M5-only model comparison](m5_model_comparison.md) and [store specialists](m5_store_specialist_experiment.md) record the alternatives and their measured tradeoffs.
- [Earlier model handoff](m5_improvement_handoff.md) and [project handoff](project-handoff.md) preserve the team's development process and decisions.

## Earlier evaluation runs

- [Fixed M5 reference](m5_reference_split_evaluation.md)
- [Favorita transfer check](retail_transfer_check.md) and [earlier Favorita model suite](favorita_model_suite_test.md)
- [Superseded shared development comparison](fev_multi_dataset_benchmark.md), retained with its feature-history defect documented
- [Full experiment catalog](experiments.md), including configuration and score files

## Generated files

The submission builder assembles [methodology](methodology.md), [interpretation and captions](report_interpretation.md), the committed comparison, the repetition audit and the figures into `final_report.md` and `3_High-4.pdf`. Edit the source sections and rebuild the PDF so both versions match. [Reproduction commands](../docs/reproduce.md#rebuild-the-pdf)
