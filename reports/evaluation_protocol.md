# Forecast and stocking evaluation protocol

## Metrics and cost convention

WAPE is sum(abs(y_hat - y)) / sum(y), calculated from individual product-store-day errors before aggregation.

Stocking cost follows the single-period newsvendor formulation. For each row, shortage is max(y - q, 0) and excess is max(q - y, 0). The project reports NSC = (c_u * total shortage + c_o * total excess) / total observed sales. Normalizing by observed units makes scores comparable across the project's differently sized windows.

The adopted default is c_u = 2 and c_o = 1. This preserves the cost ratio used in the existing experiments and gives a missed unit twice the penalty of an excess unit. The linear shortage/excess formulation is standard. The particular ratio and per-observed-unit normalization are explicit project conventions. Unit costs can be changed through the training CLI and existing dashboard cost simulator. Policy calibration must use the same costs as evaluation.

A cost-implied quantile uses alpha = c_u / (c_u + c_o), which is 2/3 under the defaults. The [MIT newsvendor lecture](https://ocw.mit.edu/courses/15-772j-d-lab-supply-chains-fall-2014/6952be57b43aa185119c6f114908bcc5_MIT15_772JF14_Newsboy.pdf) describes the shortage/excess trade-off and critical-ratio rule.

## Forecasts and physical quantities

Keep continuous nonnegative y_hat for WAPE and the required q = y_hat comparator. Report a separate operational quantity in whole units. The trainer compares floor, nearest and ceiling rules, a fixed scaled-point grid and quantile policies on earlier development windows. Rounding is selected by cost, and shortage/excess totals are scored independently of the continuous comparator. Legacy ceiling scenarios remain available for comparison.

The training pipeline selects an integer policy using earlier-window costs and retains the continuous comparator in every report. Latest-block operational scores are reported separately from the legacy comparison table. See the [accuracy and cost audit](forecast_accuracy_review.md) for the measured improvement from calibrating rounding. All policy choices and tuning stay within development.

For zero total observed sales, WAPE and NSC are undefined and are represented as null in JSON. Absolute error, shortage and excess remain reported. Invalid values, unaligned arrays and negative physical quantities are rejected. Shared computations use float64 reductions.

## Model comparison and final run

Development benchmarks use the same deterministic 50,000-row sample at each of three origins and all eligible validation rows. The benchmark LightGBM uses numeric calendar inputs and a smaller fitting budget than the full-data reference. These are distinct experiment configurations.

The current full-data forecast candidate is the round 3 ensemble. Its development WAPE is lower than the reference, while the round 1 ensemble has lower cost on the latest block under the default ratio. Forecast loss and stock cost require separate development decisions. An ensemble's stock policy must be calibrated on its own predictions.

The final test window is January 9 through June 19, 2016, inclusive, with 163 days. Existing split bookkeeping records 535,781 eligible rows and five excluded series covering 702 rows. Recompute eligibility from valid development history when scoring. Score every valid test row for eligible series.

The first final-test forecast is issued at the end of December 26, 2015. A fixed model must fit only labels through that date. Later daily forecasts may use newly observed sales once those dates fall at least fourteen days before the target. Calendar-date feature windows enforce the row-specific limit.

Before the one-time test run, record the selected model configuration, predictor definitions, fitted preprocessing and stock policy. Persist model/data/code checksums and the first fitting cutoff. The final evaluator must check prediction coverage, uniqueness, eligibility and cutoffs, then report WAPE, NSC, shortage/excess totals and the continuous comparator alongside operational quantities.

Final test scores are outstanding. Record the selected model and stock policy before the one-time evaluation.

## Reproducibility

The pinned dependencies, input hashes and sample hashes are recorded with the benchmark. Feature provenance canonicalizes LF/CRLF text line endings and accepts raw checksums from legacy reports. Published report files contain technical results and methods.

The benchmark dashboard has calculation and control-logic tests. Real-browser visual and responsive verification remains a manual review item.
