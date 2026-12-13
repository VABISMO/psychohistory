"""Numeric helpers shared by the pure-math modules.

Kept deliberately tiny. ``clamp01()`` was redefined in four modules and
``clamp()`` in another — and predictor's copy omitted the ``float()`` cast its
siblings performed, so the same expression could behave differently depending
on which module it ran in. One definition, one behaviour.

Standard-library only and free of side effects, like the rest of the math
layer, so it stays trivially unit-testable.
"""
from __future__ import annotations


def clamp(x: float, lo: float, hi: float) -> float:
    """Constrain ``x`` to the closed interval ``[lo, hi]``."""
    return max(lo, min(hi, float(x)))


def clamp01(x: float) -> float:
    """Constrain ``x`` to ``[0, 1]`` — probabilities, magnitudes, shares."""
    return clamp(x, 0.0, 1.0)
