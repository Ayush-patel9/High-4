# Development-only forecasting experiment: teammate handoff

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


Branch: `improvement/development-only-forecasting`, based on `dcd5a9f`.

## What changed and why

The existing model already uses L1 loss, which aligns with the absolute-error
numerator of WAPE. Changing to a neural model is not automatically an improvement.
This branch adds a bounded experiment with useful retail structure and retains
the original model and pipeline for comparison.

- **Same-weekday history:** means across the previous 8 and 16 eligible weekdays,
  an 8-week median, and the number of observations. These summarize weekly demand
  with less single-day noise. Windows end at `t - 14`, include that day, and use
  calendar dates rather than row offsets, so missing dates do not move the cutoff.
- **Robust and longer history:** a trailing 28-day median and 84-day mean, both
  ending at `t - 14`. Missing history remains missing; recorded zeros remain zeros.
- **Product/store context:** native categorical product and store identity, fitted
  separately within each fold, plus the existing calendar-known SNAP indicator.
  Unknown categories become missing. No global target encoding or scaling is fitted.
- **Bounded models:** original 63-leaf L1 model at 220 rounds; expanded L1,
  expanded L1 with a 365-day training-weight half-life, and expanded Poisson,
  each at 220 and 440 rounds. Poisson is a challenger, not assumed superior to L1.
  The supported objectives are documented in the
  [LightGBM parameter reference](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
- **Explicit acceptance rule:** choose minimum pooled WAPE on the two existing
  earlier development windows, subject to neither window worsening by more than
  0.25 percentage points versus the reference. Pool absolute errors and sales,
  rather than averaging fold percentages. Keep the reference on exact ties.
- **Reproducibility:** save the frozen selection before scoring the latest block,
  model files, predictions, input hashes, package versions, cutoff dates, and scores.
  Added synthetic tests and Linux CI. A separate experiment job on this branch
  runs only after tests pass, prepares development rows, trains, and uploads
  artifacts. Test jobs themselves do not download the real dataset.

The new experiment reports `q = y_hat` for both models, provisional NSC, shortage,
excess, and signed bias. Existing safety-margin/quantile scripts remain available.
This branch does not change the provisional costs or select a new stocking policy.

## Protocol and interpretation

The timeline is still the existing project's 2012-onward subset. Its last 10%
is January 9–June 19, 2016 (163 days). The preparer calculates the boundary from
timestamp coverage, not target values. It does not redefine the project scope.

Model selection uses April 4–May 15 and August 8–September 18, 2015. Each model
fits targets only through the first validation date minus 14 days. The selected
configuration is frozen before the November 28, 2015–January 8, 2016 comparison.
Features for later dates may use observations through that date minus 14 days;
this implements daily rolling decisions, not one forecast issued for the entire
42-day block. No multi-horizon recursive forecast is needed for this protocol.

The latest block was already used in the repository's earlier feature-selection
work. It must be described as development comparison, not independent test
performance. Repeated tuning on development can still overfit; this is why the
candidate list and acceptance rule are fixed before execution. Do not modify
them after seeing the latest block just to improve its score. The final holdout
is the remaining independent evaluation and should be run once after decisions
are final.

The experiment reads only named development files and rejects holdout dates in
them. A fresh-clone preparation path downloads the pinned upstream array-format
Parquet, slices all target/SNAP arrays to development dates before expanding
daily rows, and never writes, summarizes, or scores holdout targets. Downloading
and decoding the source still transports holdout bytes. Teams requiring strict
physical isolation should supply already separated development partitions from
a custodian and skip preparation.

## Run and inspect

Use Python 3.12 and `pip install -r requirements.txt`, then:

```sh
# Fresh clone only; refuses to replace existing splits.
python scripts/prepare_m5_development.py
python -m unittest discover -s tests -v
python scripts/experiment_m5.py --output-dir models/m5_experiment
```

The preparer writes its reduced schema to `data/m5_experiment_splits/`. To use
existing Phase 7 partitions, skip preparation and pass `--split-dir data/splits`
to the experiment. The latest scored rows and dates must match the split manifest. Real training uses all eligible training rows, not a
small sampled benchmark. Outputs are local and ignored by Git:

- `selection.json`: all earlier-fold trials and the frozen choice.
- `validation_report.json`: latest development reference/selected comparison,
  provenance, and cost assumptions.
- `reference_model.txt`, `selected_model.txt`, `validation_predictions.parquet`.

The selected model remains an experiment; neither the existing production
artifact nor the README's historical 64.64% score is replaced automatically.
Inspect all folds and stocking trade-offs before promoting a candidate. Lower
WAPE need not mean better NSC, especially when L1 forecasts underestimate average
demand. M5 has observed sales and no stockout indicator, so censored demand remains
an unresolved limitation. Costs remain provisional: underage 2, overage 1,
normalized by observed sales. These are now the adopted project defaults, documented in evaluation_protocol.md.

## Execution status in this change

- Python compilation and four dependency-free selection tests passed locally.
- Local feature/leakage tests and real-data training could not run: Windows
  Application Control blocked loading the pinned DuckDB native library with
  `ImportError: DLL load failed ... An Application Control policy has blocked this file`.
- All 14 tests subsequently passed on GitHub's Linux runner, and development-only
  preparation succeeded. Full-data training runs there without changing Windows
  security settings. No holdout partition is materialized or evaluated.

Training is running in [GitHub Actions run 45673866800](https://github.com/Ayush-patel9/High-4/actions/runs/45673866800)
against code commit `413a0b8`. The `m5-development-experiment` artifact will contain
the models, predictions, selection, and validation report if training succeeds.
An accuracy improvement is not yet established. This note and the complete
implementation are committed independently of the running job, so teammates can
continue from the branch even if the authoring session ends.
