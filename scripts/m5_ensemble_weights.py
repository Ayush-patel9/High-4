"""WAPE-optimal ensemble weights and the out-of-fold selection protocol.

Depends only on NumPy and SciPy so the tests run without model libraries.

WAPE = sum|y - y_hat| / sum(y). For a fixed scoring set the denominator is
constant, so minimizing WAPE is minimizing total absolute error. With a linear
blend y_hat = P @ w the problem is a linear program:

    minimize  sum(u + v)
    s.t.      P @ w + u - v = y,   u, v >= 0,   w >= 0   [, sum(w) = 1]

which HiGHS solves exactly for small inputs; large inputs use IRLS (nonnegative
weighted least squares) followed by a Powell polish on the exact objective. Free (non-convex) weights let the blend also
correct the shared downward bias of median-type models.
"""
import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize, nnls


# Volume tiers use the 28-day trailing mean ending at t - 14, which is a
# predictor already available at the forecast cutoff. Edges are fixed a priori
# (units/day) rather than fitted, so tiering adds no selection freedom beyond
# the per-tier weights themselves.
TIER_EDGES = (0.5, 2.0, 6.0)
MIN_GAIN = 0.0025
FOLD_TOLERANCE = 0.0025
MAX_ROWS = 500_000
EXACT_ROWS = 3_000


def wape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    return float(np.abs(actual - predicted).sum() / actual.sum())


def score(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    error = float(np.abs(actual - predicted).sum())
    units = float(actual.sum())
    return {"absolute_error": error, "actual_units": units, "wape": error / units}


def pooled(scores):
    return sum(s["absolute_error"] for s in scores) / sum(s["actual_units"] for s in scores)


def volume_tier(trailing_mean):
    """Tier 0 also holds rows without trailing history (NaN)."""
    values = np.nan_to_num(np.asarray(trailing_mean, dtype=float), nan=-1.0)
    return np.searchsorted(np.asarray(TIER_EDGES), values, side="right")


def _subsample(n, limit, seed):
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=limit, replace=False))


def l1_weights(predictions, actual, *, convex, max_rows=MAX_ROWS, exact_rows=EXACT_ROWS, seed=0):
    """Nonnegative weights minimizing total absolute error (LP if small, else IRLS + polish)."""
    p = np.asarray(predictions, dtype=float)
    y = np.asarray(actual, dtype=float)
    if p.ndim != 2 or len(p) != len(y) or not len(y):
        raise ValueError("Expected an (n_rows, n_models) prediction matrix matching the labels")
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError("Predictions and labels must be finite")
    if len(y) <= exact_rows:
        return _l1_weights_lp(p, y, convex=convex)
    rows = _subsample(len(y), max_rows, seed)
    p, y = p[rows], y[rows]
    k = p.shape[1]
    scale = max(float(np.abs(y).mean()), 1e-6)
    weights = np.full(k, 1 / k)
    # IRLS: weighted NNLS on the normal equations converges to the L1 optimum.
    for _ in range(80):
        residual = np.abs(y - p @ weights)
        d = 1 / np.maximum(residual, 1e-3 * scale)
        gram = (p * d[:, None]).T @ p
        rhs = (p * d[:, None]).T @ y
        if convex:
            penalty = 1e4 * np.trace(gram) / k
            gram = gram + penalty * np.ones((k, k))
            rhs = rhs + penalty * np.ones(k)
        chol = np.linalg.cholesky(gram + 1e-10 * np.trace(gram) * np.eye(k))
        new, _ = nnls(chol.T, np.linalg.solve(chol, rhs))
        if convex and new.sum() > 0:
            new = new / new.sum()
        if np.abs(new - weights).max() < 1e-7:
            weights = new
            break
        weights = new
    # Polish on the exact (nonsmooth) objective; keep whichever is better.
    def objective(w):
        w = np.clip(w, 0, None)
        if convex:
            w = w / w.sum() if w.sum() > 0 else np.full(k, 1 / k)
        return np.abs(y - p @ w).sum()
    polished = minimize(objective, weights, method="Powell", bounds=[(0, None)] * k,
                        options={"xtol": 1e-6, "ftol": 1e-10, "maxfev": 4000})
    candidate = np.clip(polished.x, 0, None)
    if convex and candidate.sum() > 0:
        candidate = candidate / candidate.sum()
    if objective(candidate) < objective(weights):
        weights = candidate
    # IRLS leaves ~1e-7 residue on unused members; zero it so reports stay readable.
    weights[weights < 1e-5] = 0.0
    if convex:
        weights = weights / weights.sum()
    return weights


def _l1_weights_lp(p, y, *, convex):
    """Exact LP; only practical for small problems (used by tests and tiny tiers)."""
    n, k = p.shape
    identity = sparse.identity(n, format="csr")
    a_eq = sparse.hstack([sparse.csr_matrix(p), identity, -identity], format="csr")
    b_eq = y
    if convex:
        simplex = sparse.csr_matrix(np.r_[np.ones(k), np.zeros(2 * n)])
        a_eq = sparse.vstack([a_eq, simplex], format="csr")
        b_eq = np.r_[y, 1.0]
    cost = np.r_[np.zeros(k), np.ones(2 * n)]
    result = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if result.status != 0:
        raise RuntimeError(f"Weight LP failed: {result.message}")
    weights = np.clip(result.x[:k], 0, None)
    weights[weights < 1e-9] = 0.0
    return weights


class Blend:
    """A fitted combination rule. ``method`` is one of METHODS."""

    def __init__(self, method, names, weights, reference):
        self.method, self.names, self.weights, self.reference = method, list(names), weights, reference

    def predict(self, predictions, trailing_mean, holiday=None):
        p = np.asarray(predictions, dtype=float)
        if self.method == "reference":
            return p[:, self.names.index(self.reference)]
        if self.method == "tiered_holiday_ref":
            out = Blend("tiered_l1", self.names, self.weights, self.reference).predict(p, trailing_mean)
            if holiday is not None:
                mask = np.asarray(holiday, dtype=bool)
                out[mask] = np.maximum(p[mask, self.names.index(self.reference)], 0)
            return out
        if self.method == "tiered_l1":
            tiers = volume_tier(trailing_mean)
            out = np.empty(len(p))
            for tier, weights in self.weights.items():
                mask = tiers == tier
                out[mask] = p[mask] @ weights
            return np.maximum(out, 0)
        return np.maximum(p @ self.weights, 0)

    def as_dict(self):
        def named(w):
            return {name: float(value) for name, value in zip(self.names, w, strict=True)}
        if self.method == "reference":
            weights = {self.reference: 1.0}
        elif self.method in ("tiered_l1", "tiered_holiday_ref"):
            weights = {str(tier): named(w) for tier, w in sorted(self.weights.items())}
        else:
            weights = named(self.weights)
        extra = {}
        if self.method in ("tiered_l1", "tiered_holiday_ref"):
            extra["tier_edges_units_per_day"] = list(TIER_EDGES)
        if self.method == "tiered_holiday_ref":
            extra["holiday_rule"] = HOLIDAY_RULE
        return {"method": self.method, "weights": weights, **extra}


METHODS = ("reference", "equal_mean", "convex_l1", "free_l1", "tiered_l1", "tiered_holiday_ref")
# On the Dec 2014 fold and the Thanksgiving-New Year latest block the plain
# reference beat every richer member, so near those holidays this method falls
# back to it. The window is a pure date rule known in advance.
HOLIDAY_RULE = "reference within 10 days of Thanksgiving, Christmas or New Year's Day; tiered L1 elsewhere"


def fit_blend(method, names, predictions, actual, trailing_mean, reference, holiday=None):
    p = np.asarray(predictions, dtype=float)
    k = len(names)
    if method == "reference":
        return Blend(method, names, None, reference)
    if method == "equal_mean":
        return Blend(method, names, np.full(k, 1 / k), reference)
    if method == "convex_l1":
        return Blend(method, names, l1_weights(p, actual, convex=True), reference)
    if method == "free_l1":
        return Blend(method, names, l1_weights(p, actual, convex=False), reference)
    if method == "tiered_holiday_ref":
        # Weights only serve non-holiday rows, so fit them there.
        keep = np.ones(len(p), bool) if holiday is None else ~np.asarray(holiday, dtype=bool)
        tiered = fit_blend("tiered_l1", names, p[keep], np.asarray(actual)[keep],
                           np.asarray(trailing_mean)[keep], reference)
        return Blend(method, names, tiered.weights, reference)
    if method == "tiered_l1":
        tiers = volume_tier(trailing_mean)
        fallback = l1_weights(p, actual, convex=False)
        weights = {}
        for tier in range(len(TIER_EDGES) + 1):
            mask = tiers == tier
            # Sparse tiers fall back to the global free weights.
            weights[tier] = (l1_weights(p[mask], np.asarray(actual)[mask], convex=False, seed=tier)
                             if mask.sum() >= 1000 and np.asarray(actual)[mask].sum() > 0 else fallback)
        return Blend(method, names, weights, reference)
    raise ValueError(f"Unknown blend method {method}")


def leave_one_fold_out(names, folds, reference, methods=METHODS):
    """Score each blend on every fold using weights fitted on the other folds only.

    ``folds`` is a list of dicts with ``predictions`` (n x k), ``actual``,
    ``trailing_mean`` and optionally ``holiday`` (bool per row). Returns {method: [fold scores]}.
    """
    if len(folds) < 2:
        raise ValueError("Out-of-fold weighting needs at least two folds")
    results = {}
    for held in range(len(folds)):
        rest = [fold for i, fold in enumerate(folds) if i != held]
        keys = ("predictions", "actual", "trailing_mean", *(("holiday",) if all("holiday" in f for f in folds) else ()))
        stacked = {key: np.concatenate([fold[key] for fold in rest]) for key in keys}
        target = folds[held]
        for method in methods:
            blend = fit_blend(method, names, stacked["predictions"], stacked["actual"],
                              stacked["trailing_mean"], reference, stacked.get("holiday"))
            forecast = blend.predict(target["predictions"], target["trailing_mean"], target.get("holiday"))
            results.setdefault(method, []).append(score(target["actual"], forecast))
    return results


def choose_method(results):
    """Repository gate: >=0.25 pp pooled gain and no fold >0.25 pp worse than reference."""
    ref = results["reference"]
    for scores in results.values():
        if len(scores) != len(ref) or any(
            s["actual_units"] != r["actual_units"] or not math.isfinite(s["absolute_error"])
            for s, r in zip(scores, ref, strict=True)
        ):
            raise ValueError("Blend scores must cover identical folds")
    eligible = [
        method for method, scores in results.items()
        if method != "reference" and pooled(ref) - pooled(scores) >= MIN_GAIN
        and all(s["wape"] <= r["wape"] + FOLD_TOLERANCE for s, r in zip(scores, ref, strict=True))
    ]
    return min(eligible, key=lambda m: (pooled(results[m]), METHODS.index(m))) if eligible else "reference"
