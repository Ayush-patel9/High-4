# Experiment catalog

The authoritative common two-dataset results are in [final_report.md](final_report.md). The following earlier experiments retain their own configurations, sample budgets and evaluation windows. A development result is not a final test score. Original holdout flags record that run's scope, not the current project's global test-access status. Historical ensemble member fits have not all been independently rerun for this consolidation; their committed numerical identities and selection logic were inspected. The new final eight-model fits on both datasets were run and independently reconciled with saved forecasts.

| Experiment | Scope and purpose | Evidence |
| --- | --- | --- |
| M5 data/cleaning audit | Source schema, valid zeros, spikes, missingness and eligibility | [Audit](m5_data_audit.md), [cleaning totals](m5_cleaning_audit.json) |
| M5 repetition audit | Development validation only. Measures 14-day repeats, missed peaks and baseline error. | [Analysis and figure](m5_repetition.md), [aggregate results](m5_repetition_audit.json) |
| M5 feature selection | Calendar-safe lags, shifted rolling history, feature subsets and frozen 21 predictors | [Frozen selection](m5_final_feature_selection.json) |
| M5 reference and stocking | Full-training L1 reference, quantile model, margins and earlier-origin policy calibration | [Validation diagnostics](m5_validation_diagnostics.md), [accuracy analysis](forecast_accuracy_analysis.md) |
| M5 three-origin benchmark | Eight pipelines including Ridge and PCA + Ridge; 50,000 fit rows per origin; development only | [Results](m5_benchmark_results.md) |
| M5 forests/shared history | Alternative model objectives and cross-store historical predictors | [Forest report](m5_forest_tuning.json), [shared history](m5_shared_history_tuning.json) |
| M5 weighted ensembles | Three rounds of validation-only blends with seasonal-fold evaluation | [Ensemble report](m5_ensemble_results.md) |
| M5 store specialists | Per-store challenger; separate development estimate | [Specialist experiment](m5_store_specialist_experiment.md) |
| M5 fixed-reference split check | Saved 21-feature model on full training, validation and test; 60.06% test WAPE | [Split results](m5_reference_split_evaluation.md) |
| Favorita transfer diagnostic | Same 21-feature reference recipe retrained on 40% series; 14.32% test WAPE | [Transfer check](retail_transfer_check.md) |
| Favorita original family suite | Eight models, 21 predictors, 250,000 fit rows; LightGBM 14.77% test WAPE | [Suite](favorita_model_suite_test.md) |
| Shared development experiment | Superseded because embargo-gap context was filtered before window features | [Explanation](fev_multi_dataset_benchmark.md) |
| Corrected final common comparison | Same 17 features and eight models, both datasets; train-sample, validation and test; three analyses | [Final report](final_report.md), [results](final_comparison.json) |

The dashboard's Experiments page indexes the score configurations in each archived JSON and links the exact source. Model variants and sample budgets must remain separate. The earlier M5-only 250,000-row model comparison is documented in [m5_model_comparison.md](m5_model_comparison.md); its original measured row-level report was not included in the remote branch, so its text is supplementary rather than a source of authoritative final numbers.
