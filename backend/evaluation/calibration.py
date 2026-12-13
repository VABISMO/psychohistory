"""Fit and apply a probability calibration correction.

The problem it addresses
------------------------
A forecaster can rank well and still be wrong in magnitude. The retrospective
runs show exactly that: AUC 0.93 on the contemporary set, yet events that
happened were assigned p=0.47 where the base rate was 0.64. Proper scoring
rules punish the gap between ranking and magnitude, and a fitted correction
recovers most of it.

Method
------
Platt scaling: fit ``a`` and ``b`` in ``sigmoid(a * logit(p) + b)`` by
minimising log loss over the (forecast, outcome) pairs. Two parameters is the
right size for n≈100 — isotonic regression has no fixed cost and would happily
memorise a sample this small.

Why it is not applied to production probabilities
-------------------------------------------------
Fitting needs ground truth. The tree's ``stability_index`` has none: there is
no dataset mapping a branch node to what actually happened, so there is
nothing to fit against and applying a correction fitted on *question* answers
to *branch* answers would be guesswork wearing a number. This module therefore
measures and reports the size of the prize, and is ready to apply the moment
such pairs exist.

Pure standard library, no side effects.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

_EPS = 1e-9
# Bounds keep logit() finite and stop the optimiser from wandering into
# regions where the sigmoid is numerically flat.
_P_MIN, _P_MAX = 1e-4, 1.0 - 1e-4


def _clip(p: float) -> float:
    return min(_P_MAX, max(_P_MIN, float(p)))


def logit(p: float) -> float:
    """log(p / (1 - p)), with p clamped away from 0 and 1."""
    p = _clip(p)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _log_loss(ps: Sequence[float], ys: Sequence[int], a: float, b: float) -> float:
    total = 0.0
    for p, y in zip(ps, ys):
        q = _clip(sigmoid(a * logit(p) + b))
        total -= y * math.log(q) + (1 - y) * math.log(1.0 - q)
    return total / len(ps)


def fit_platt(
    ps: Sequence[float],
    ys: Sequence[int],
) -> Tuple[float, float]:
    """Return ``(a, b)`` minimising log loss, or ``(1.0, 0.0)`` when the fit
    would not improve on leaving the forecasts alone.

    Coarse grid first, then a local refinement: the surface is smooth and
    two-dimensional, so this converges in milliseconds without a dependency.
    """
    _validate(ps, ys)
    best = (1.0, 0.0)
    best_loss = _log_loss(ps, ys, 1.0, 0.0)

    # Scale a coarsely; b spans the range of plausible global shifts.
    for a in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
        for b in (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5):
            loss = _log_loss(ps, ys, a, b)
            if loss < best_loss:
                best_loss, best = loss, (a, b)

    a0, b0 = best
    for da in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
        for db in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
            a, b = a0 + da, b0 + db
            if a <= 0:
                continue
            loss = _log_loss(ps, ys, a, b)
            if loss < best_loss:
                best_loss, best = loss, (a, b)

    return best


def apply(ps: Sequence[float], a: float, b: float) -> List[float]:
    """Correct forecasts with a fitted ``(a, b)``."""
    return [sigmoid(a * logit(p) + b) for p in ps]


def _validate(ps: Sequence[float], ys: Sequence[int]) -> None:
    if not ps or len(ps) != len(ys):
        raise ValueError("forecasts and outcomes must be non-empty and the same length")
    if any(y not in (0, 1) for y in ys):
        raise ValueError("outcomes must be 0 or 1")
    if len(set(ys)) < 2:
        raise ValueError("need both outcomes to fit a correction")


def evaluate(
    ps: Sequence[float],
    ys: Sequence[int],
) -> Dict[str, object]:
    """Score forecasts before and after the correction, so the size of the
    improvement is visible rather than assumed."""
    _validate(ps, ys)
    a, b = fit_platt(ps, ys)
    corrected = apply(ps, a, b)

    def _brier(vals: Sequence[float]) -> float:
        return sum((v - y) ** 2 for v, y in zip(vals, ys)) / len(vals)

    def _ece(vals: Sequence[float], bins: int = 5) -> float:
        buckets: List[List[Tuple[float, int]]] = [[] for _ in range(bins)]
        for v, y in zip(vals, ys):
            buckets[min(bins - 1, int(v * bins))].append((v, y))
        total = sum(len(b) for b in buckets)
        err = 0.0
        for bucket in buckets:
            if not bucket:
                continue
            mean_p = sum(v for v, _ in bucket) / len(bucket)
            frac_y = sum(y for _, y in bucket) / len(bucket)
            err += len(bucket) / total * abs(mean_p - frac_y)
        return err

    raw_brier, fit_brier = _brier(ps), _brier(corrected)
    return {
        "a": round(a, 4),
        "b": round(b, 4),
        "brier_raw": round(raw_brier, 4),
        "brier_calibrated": round(fit_brier, 4),
        "ece_raw": round(_ece(ps), 4),
        "ece_calibrated": round(_ece(corrected), 4),
        "n": len(ps),
        "improvement": round(raw_brier - fit_brier, 4),
        "mean_p_raw": round(sum(ps) / len(ps), 4),
        "mean_p_calibrated": round(sum(corrected) / len(corrected), 4),
        "base_rate": round(sum(ys) / len(ys), 4),
    }
