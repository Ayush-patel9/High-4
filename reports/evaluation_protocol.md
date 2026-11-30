# Evaluation protocol

The authoritative protocol, exact predictors, column audit, dates, eligibility and limitations are in [final_report.md](final_report.md), sections 1-10. Results are in [final_comparison.json](final_comparison.json). Each dataset has one designated test period. The [evaluation history](../docs/evaluation-history.md) lists the separate configurations that scored those dates, including the final fixed model comparison.

Every target-date history feature ends at t-14; calendar features are known ahead. All shared models fit the same 250,000 permitted training rows per dataset, with transformations fitted on that sample only. Full history is retained while generating window features, including the embargo gap. The model is fixed during validation/test, while observations become usable as rolling history after fourteen days.

All eligible rows are scored, and every estimator produces y_hat and q. The continuous q=y_hat comparator is mandatory. M5 adds fixed nearest-integer quantities; Favorita preserves fractional units. Costs are shortage 2 and excess 1, normalized by observed sales. These are documented assumptions. Model choice or tuning informed by the test scores would require a separate future evaluation.
