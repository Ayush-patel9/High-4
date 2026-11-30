# Weighted ensemble experiments

> Historical experiment record. Current submission results and test-access limitations are in [the final report](final_report.md). Claims about a reserved holdout describe this experiment's original execution only.


Three rounds of weighted ensembles were evaluated against the Phase 7 LightGBM reference on development data only. The round 3 ensemble is the proposed candidate for the one-time final holdout evaluation. **The holdout (January 9 to June 19, 2016) has not been read.**

## Summary

| Model | Six earlier folds, pooled WAPE | Latest development block WAPE | Latest block provisional NSC |
| --- | ---: | ---: | ---: |
| Phase 7 reference | 64.00% | 64.64% | 1.0724 |
| Round 1: tiered blend, 8 members | 63.25% | 63.73% | **1.0667** |
| Round 2: convex blend, 8 members | not run on six folds | 65.04% | 1.0827 |
| **Round 3: tiered blend, 7 members** | **62.93%** | **63.41%** | 1.0729 |

Round 3 improves on the reference by 1.07 WAPE points across six earlier folds and by 1.23 points on the latest block. It improves on every individual fold. The latest block was used in the team's earlier feature work, so it is a development comparison rather than an independent test.

## Protocol

- **Forecast timing is unchanged.** Every predictor for date `t` uses sales through `t − 14`, selected by calendar date. Each fold's models fit only labels available at that fold's first forecast cutoff.
- **Blend weights are learned out of fold.** Each fold is scored with weights fitted on the other folds only. Weights minimize total absolute error, which is the WAPE numerator, using nonnegative least absolute deviations (IRLS with an exact-objective polish).
- **The selection is frozen before the latest block is read.** `selection.json` is written first. In rounds 2 and 3 the latest block's features are built only after that file exists.
- **The promotion gate is the repository rule.** A blend must improve pooled WAPE by at least 0.25 points and may not be more than 0.25 points worse than the reference on any fold. Otherwise the reference is kept.
- **The holdout is excluded.** Scripts fail if any input row is dated January 9, 2016 or later, and every report records `holdout_read: false`.

## Blend methods

| Method | Rule |
| --- | --- |
| `equal_mean` | Average all members. |
| `convex_l1` | Nonnegative weights summing to 1, minimizing absolute error. |
| `free_l1` | Nonnegative weights with no sum constraint. The blend can rescale biased members. |
| `tiered_l1` | Separate `free_l1` weights for four sales-volume tiers. The tier is the 28-day mean ending at `t − 14`, with edges at 0.5, 2, and 6 units per day. |

## Round 1: model diversity on the Phase 7 features

The eight members were the reference, LightGBM L1 with item and store categories, LightGBM Tweedie, LightGBM log-target Huber, XGBoost L1, XGBoost Tweedie, a random forest on log sales, and a same-weekday median baseline. All member settings were fixed before fitting.

Selected on the Apr, Aug and Oct 2015 folds, the tiered blend scored 61.53% out of fold against 62.23% for the reference. The blend put nonzero weight on only three members: the reference, the ID model and log-Huber. XGBoost, the forest and both Tweedie models received zero weight.

[`m5_ensemble_round1.json`](m5_ensemble_round1.json) · [`m5_ensemble_round1_seasonal_rescore.json`](m5_ensemble_round1_seasonal_rescore.json)

## Round 2: extended features (not promoted)

Round 2 added about 80 leakage-tested predictors:

- Same-weekday means and medians.
- 84- and 182-day history, 28-day median and maximum.
- Days since last sale and series age.
- Other-store, item-total and store-total history.
- Annual same-weekday lags.
- Rule-based distances to US holidays.

It scored 61.18% out of fold on the original three folds but 65.04% on the latest block, worse than the reference. Every extended member was worse than the reference in the Thanksgiving to New Year period.

**Lesson:** the original three folds contain no holiday season, so they could not detect this.

[`m5_ensemble_round2.json`](m5_ensemble_round2.json)

## Round 3: combined members on six seasonal folds

Round 3 added three earlier folds to the original Apr, Aug and Oct 2015 windows:

- November 29, 2014 to January 9, 2015, covering the prior holiday season.
- January 10 to February 20, 2015.
- February 21 to April 3, 2015.

The second and third cover the same season as the holdout. The members were the reference, round 1's ID and log-Huber models (reproduced exactly), round 2's two regularized extended L1 models, an extended Tweedie model and the weekday baseline.

| Fold | Reference | Round 1 (frozen weights) | Round 3 (out of fold) |
| --- | ---: | ---: | ---: |
| Nov 29, 2014 – Jan 9, 2015 | 67.85% | 67.33% | **67.12%** |
| Jan 10 – Feb 20, 2015 | 63.96% | 63.13% | **62.91%** |
| Feb 21 – Apr 3, 2015 | 66.23% | 65.25% | **64.85%** |
| Apr 4 – May 15, 2015 | 64.87% | 64.20% | **64.10%** |
| Aug 8 – Sep 18, 2015 | 59.49% | 59.02% | **58.42%** |
| Oct 3 – Nov 13, 2015 | 62.70% | 61.71% | **61.33%** |

Round 1's scores on the three new folds use its frozen weights from the original folds, so they are fully out of sample for it. The convex and free blends were rejected by the gate because each was about 0.33 points worse than the reference on the 2014 holiday fold.

**Frozen round 3 weights.** Weights are rounded; they need not sum to 1.

| Volume tier (units/day) | Members and weights |
| --- | --- |
| Below 0.5 | Reference 0.88 |
| 0.5 to 2 | Regularized extended L1 0.68, small extended L1 0.28, reference 0.03 |
| 2 to 6 | Regularized extended L1 0.61, round 1 log-Huber 0.26, small extended L1 0.10, Tweedie 0.04 |
| 6 and above | Regularized extended L1 0.53, round 1 log-Huber 0.38, Tweedie 0.11 |

Slow sellers keep the scaled-down reference, where richer models hurt in holiday periods. Faster sellers use the extended L1 models.

[`m5_ensemble_round3.json`](m5_ensemble_round3.json)

## Limitations

- **The latest block is not an independent test.** It was used in earlier feature work. Round 2's result on it also motivated round 3's added folds.
- **Member rounds share folds with the blend weights.** Each member's boosting rounds were chosen from fixed checkpoints on the same folds as the blend weights, so the fold scores are slightly optimistic.
- **Round 3 under-forecasts more than the reference.** On the latest block its total forecast is 24.3% below observed sales, compared with 20.6% for the reference. It has fewer excess units (52,330 against 59,040) but more short units (117,513 against 114,101). Under the provisional 2:1 cost its NSC (1.0729) is about equal to the reference (1.0724), and round 1 is lower (1.0667). Stocking policy should be calibrated separately.
- **Holiday periods remain the weakest case.** Every model under-forecasts December by 15–29%.
- **Prices are still excluded, consistent with the project rule.**

## Reproduce

Run from `scripts/` after the Phase 7 data pipeline:

```sh
python ensemble_m5.py --output-dir ../models/m5_ensemble                       # round 1
python ensemble_m5_extended.py --output-dir ../models/m5_ensemble_extended    # round 2
python ensemble_m5_extended.py --profile combined --seasonal-folds \
    --output-dir ../models/m5_ensemble_combined                               # round 3
python rescore_m5_blend.py --selection ../models/m5_ensemble/selection.json \
    --report ../models/round1_seasonal_rescore.json                          # round 1 on new folds
```

Round 1 takes about 40 minutes on a 16-core machine. Rounds 2 and 3 take about 55 and 80 minutes. The extended feature cache (`data/features_extended/`) is built from the training split on first use.
