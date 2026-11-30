# Reproduce High-4

Use Python 3.12. Each section shows which inputs it needs and which outputs it creates. Run the commands from the repository root.

## View existing results

Open [the report](../reports/3_High-4.pdf), [the figure gallery](../reports/figures/README.md) or [the dashboard](../dashboard/index.html). The dashboard can be opened directly in a browser using the local checkout. [Live forecast setup](../README.md#run-a-live-forecast)

## Start a Python environment

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`. Node.js 24 runs the dashboard logic checks.

```sh
python -m unittest discover -s tests -v
node tests/dashboard_benchmarks.test.cjs
node tests/dashboard_final.test.cjs
```

## Rebuild the PDF

```sh
python -m pip install -r requirements-report.txt
python scripts/build_submission.py --report-only
```

This reads committed summaries and figures and writes `reports/final_report.md` and `reports/3_High-4.pdf`. See [report sources](../reports/README.md#generated-files) for where to edit the writing.

## Development-only diagnostics

With the original M5 development feature bundle available, run:

```sh
python scripts/audit_m5_repetition.py --plot reports/figures/m5_repetition.png
```

To recreate the feature bundle from scratch, use a fresh output path. The preparation script checks the source hash and writes only development partitions. The full upstream archive includes the test period, so obtaining that archive transports its bytes.

```sh
python scripts/prepare_m5_development.py
python scripts/build_m5_features.py --split-dir data/m5_experiment_splits --output-dir data/rebuilt_features
python scripts/audit_m5_repetition.py --features data/rebuilt_features/validation.parquet --plot reports/figures/m5_repetition.png
```

The audit reads only the specified validation feature file and the saved reference model. It generates the aggregate JSON and figure without fitting a model or scoring the test period. [Audit details](../reports/m5_repetition.md)

## Reproduce the final comparison

This route fits all eight models and scores the designated test periods. For a report review, use the committed artifacts or the PDF rebuild above. [Evaluation history](evaluation-history.md)

```sh
python scripts/prepare_m5_development.py
python scripts/fetch_fev_favorita_1d.py
python scripts/run_final_comparison.py --output-dir models/final_comparison_reproduction
python -m pip install -r requirements-report.txt
python scripts/profile_retail_data.py
python scripts/build_submission.py --run-dir models/final_comparison_reproduction
python scripts/verify_final_results.py --run-dir models/final_comparison_reproduction
python scripts/build_experiment_catalog.py
```

If both pinned source archives are already available, start with the evaluator. Choose a new run directory. The builder refreshes the report, main dashboard bundle, shared-comparison charts and model/prediction archives. Hardware and operating system can change timings. [Saved artifact schema](../results/README.md)
