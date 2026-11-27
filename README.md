# High-4

High-4 forecasts daily product–store sales and compares stocking policies 14 days ahead. It uses 4,548,856 Walmart M5 daily observations for 823 products at four California stores. The forecast target is observed units sold.

The global LightGBM model achieved **64.64% WAPE on development validation**, compared with 74.60% for the best simple baseline. The January 9–June 19, 2016 holdout is reserved for final evaluation. Stocking-cost results use the provisional assumptions documented in the validation report.

## Dashboard

Open [dashboard/index.html](dashboard/index.html) in a browser. It uses the saved Phase 7 development predictions to compare sales, forecast errors, and stocking policies. Store and date filters carry across views and are restored when the page reloads. In Error analysis, sort the daily breakdown and select a date to pin its chart values. CSV exports include the active store and date filters. Exports from Stock policies also include the active cost scenario.

After reproducing the Phase 7 run, refresh the dashboard data from its validation artifacts:

```sh
python scripts/export_m5_dashboard.py --model-dir models/m5_phase7_reproduced
```

## Reproduce from a fresh clone

Use Python 3.12. On macOS, LightGBM requires the OpenMP runtime `libomp`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_m5_subset.py
python scripts/clean_m5.py
python scripts/split_m5_data.py
python scripts/audit_m5_data.py --cleaning-only
python scripts/build_m5_features.py
python -m unittest discover -s tests -v
python scripts/train_m5_models.py --output-dir models/m5_phase7_reproduced
```

The preparation script downloads a pinned [AutoGluon M5 release](https://huggingface.co/datasets/autogluon/fev_datasets/blob/c1ac4ab07c90fed2da7c54d320ee9ded72a74dfe/m5/1D/train-00000-of-00001.parquet), verifies its checksum, and creates the California `FOODS_3` subset under `data/`. The data partitions, feature Parquets, and row-level predictions are generated locally. Training reads development data and the committed [frozen feature list](reports/m5_final_feature_selection.json).

## Development-only improvement experiment

See [the teammate handoff](reports/m5_improvement_handoff.md) for the proposed
features, selection protocol, limitations, and execution status. This experiment
does not replace the committed Phase 7 model or claim a measured accuracy gain.

On a fresh clone with the Python dependencies installed:

```sh
python scripts/prepare_m5_development.py
python -m unittest discover -s tests -v
python scripts/experiment_m5.py --output-dir models/m5_experiment
```

Preparation writes to `data/m5_experiment_splits/`. To reuse Phase 7 files, skip
preparation and pass `--split-dir data/splits` to the experiment. The experiment reads these development files
directly; rebuilding the original feature Parquets is unnecessary. It refuses to
overwrite outputs. The upstream download contains complete series arrays; the
development-only preparer slices them before expanding daily targets and does
not create a holdout partition. For physical separation from all holdout bytes,
use development partitions supplied by a data custodian.

## Cross-store forecasting experiment

With the existing Phase 7 development features and development splits in place:

```sh
python scripts/tune_m5_shared_history.py --report models/m5_shared_history_reproduced.json
```

The script compares the current LightGBM with candidates that add sales history from other stores and prior-year holiday sales. The three rolling folds each use a 14-day forecast cutoff. The script records the selection before loading the latest validation block. See the [cross-store validation report](reports/m5_shared_history_tuning.json) for the trial scores.

## Project references

- [Problem statement](Topic3_Retail_Stock_Planning.pdf) and [project decision log](BRAIN.md)
- [Dataset selection and data audit](reports/m5_data_audit.md)
- [Validation report](models/m5_phase7/validation_report.json)
- [Development error analysis and stocking trade-offs](reports/m5_validation_diagnostics.md), including the command for reproducing store, volume, and zero-sales comparisons from Phase 7 predictions
- [Point forecast model](models/m5_phase7/point_model.txt) and [stocking quantile model](models/m5_phase7/quantile_model.txt)
