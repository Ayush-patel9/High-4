"""Dependency-free selection rule for the bounded development experiment."""
import math


def choose_trial(trials):
    """Require improvement on pooled WAPE and no >0.25 point fold regression."""
    ref = trials[("reference", 220)]
    if not ref:
        raise ValueError("At least one tuning fold is required")
    for scores in trials.values():
        if len(scores) != len(ref):
            raise ValueError("Candidates must cover identical folds")
        for score, reference in zip(scores, ref, strict=True):
            if (score["actual_units"] <= 0 or score["actual_units"] != reference["actual_units"]
                    or not math.isfinite(score["absolute_error"]) or score["absolute_error"] < 0
                    or not math.isclose(score["wape"], score["absolute_error"] / score["actual_units"])):
                raise ValueError("Invalid or incomparable fold metrics")
    def pooled(scores):
        return sum(s["absolute_error"] for s in scores) / sum(s["actual_units"] for s in scores)
    eligible = [key for key, scores in trials.items()
                if all(s["wape"] <= r["wape"] + 0.0025 for s, r in zip(scores, ref, strict=True))]
    # Keep the reference on exact ties; fewer rounds breaks remaining ties.
    return min(eligible, key=lambda key: (pooled(trials[key]), key != ("reference", 220), key[1], key[0]))
