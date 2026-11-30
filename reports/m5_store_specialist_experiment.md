# Per-store LightGBM specialist experiment

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


## Method

This M5-only experiment compared the pooled LightGBM reference with a per-store LightGBM specialist and a simple weekday baseline. It used six chronological 42-day development folds, 14-day forecast cutoffs, and leave-one-fold-out blend selection. The run used the M5-only combined profile with `--profile store_specialist --seasonal-folds --holiday-fallback`; planned prices remained excluded. The reserved M5 holdout was not read.

The selection rule required at least a 0.25 percentage-point pooled WAPE gain over the reference and no fold more than 0.25 points worse. It selected a tiered holiday-aware blend for further development validation.

## Seasonal-fold results

| Fold | Pooled reference WAPE | Specialist blend WAPE |
| --- | ---: | ---: |
| Nov 29, 2014–Jan 9, 2015 | 67.85% | 67.78% |
| Jan 10–Feb 20, 2015 | 63.96% | 63.49% |
| Feb 21–Apr 3, 2015 | 66.23% | 65.86% |
| Apr 4–May 15, 2015 | 64.87% | 64.03% |
| Aug 8–Sep 18, 2015 | 59.49% | 59.05% |
| Oct 3–Nov 13, 2015 | 62.70% | 62.46% |
| **Pooled** | **64.00%** | **63.59%** |

The blend improves pooled WAPE by 0.41 percentage points and improves all six folds. On the latest Nov 28, 2015–Jan 8, 2016 development block, the selected blend scores **64.76% WAPE**, versus **64.64%** for the reference. The standalone specialist scores 66.12%. The existing Round 3 candidate remains at 63.41% on that block.

## Decision

Do not replace or promote the current M5 candidate with the per-store specialist blend. The six-fold out-of-fold result is promising, but the latest development check is slightly worse than the reference and materially worse than Round 3. No final holdout score exists.

The specialist was not tested on Favorita. The course’s eight-model benchmark and three analyses were run on both M5 and Favorita with the shared feature and evaluation pipeline. Since this M5-specific specialist failed the latest-block promotion check, we did not extend that extra experiment to Favorita or make a cross-dataset specialist claim.

## Reproduction

```sh
python scripts/ensemble_m5_extended.py --profile store_specialist --seasonal-folds --holiday-fallback --output-dir models/m5_accuracy_improvement/store_specialist_only_v1
```

The machine-readable report and development-validation predictions are under the ignored `models/m5_accuracy_improvement/store_specialist_only_v1/` directory. It records `holdout_read: false`.
