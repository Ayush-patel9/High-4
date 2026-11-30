# Forecast and fitted-model artifacts

`final_forecasts.zip` contains `m5_test_predictions.parquet` and `favorita_test_predictions.parquet`. They include every eligible test row, ordered by series/date, with columns:

| Column | Meaning |
| --- | --- |
| series_id, store_id, date | Observation key and store |
| units_sold | Observed target, retained in native units |
| forecast_cutoff | Target date minus fourteen days |
| y_hat_MODEL | Nonnegative point forecast for each of eight model families |
| q_MODEL | Fixed operational quantity for the corresponding forecast |

Continuous q=y_hat is always available directly from each forecast column and is the fair NSC comparator. M5 q columns use nearest integer; Favorita q columns preserve continuous fractional sales units. Quantity and forecast columns must not be interchanged when reproducing their respective cost totals.

M5 has 535,781 eligible rows and Favorita 106,808. Five M5 test-only series with 702 rows are excluded. No Favorita series is excluded. The final common-protocol report records exact windows and metric totals. Model names match `reports/final_comparison.json` and the dashboard.

`models/final/m5_models.zip` and `models/final/favorita_models.zip` each contain eight fitted models. LightGBM is stored as native text; other models use Python pickle with the pinned runtime versions. The PCA file contains its complete fitted scaling/PCA/Ridge pipeline. Predictor order, the fixed -1 missing-history sentinel and nonnegative output clipping are defined in `scripts/run_final_comparison.py`. Model-file hashes are recorded in the report. Only load artifacts from a trusted source, since Python pickle can execute code.

`artifact_manifest.json` records archive hashes and byte sizes. To inspect the tables without extracting:

```python
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import duckdb

with TemporaryDirectory() as folder, ZipFile("results/final_forecasts.zip") as archive:
    path = archive.extract("m5_test_predictions.parquet", folder)
    forecasts = duckdb.sql("SELECT * FROM read_parquet(?) LIMIT 5", params=[path]).df()
    print(forecasts)
```

The example uses the project's pinned dependencies. To independently reconcile generated results, run `scripts/verify_final_results.py` against the reproduced local run directory. Both test periods were already observed during development diagnostics; these archives do not establish a new blind evaluation.
