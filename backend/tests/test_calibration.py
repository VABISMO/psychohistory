"""Calibration fitting tests (evaluation/calibration.py).

Pure numeric module, so these are property checks rather than fixtures: the
fitter must move forecasts toward the base rate, never make log loss worse,
and refuse data it cannot legitimately fit.

Run:  backend/venv/bin/python -m pytest backend/tests/test_calibration.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation import calibration as C


def _biased(n_yes: int, n_no: int, stated: float):
    """A forecaster that under-states: says `stated` whatever the truth is."""
    ys = [1] * n_yes + [0] * n_no
    ps = [stated] * len(ys)
    return ps, ys


def test_sigmoid_and_logit_are_inverses():
    for p in (0.01, 0.25, 0.5, 0.75, 0.99):
        assert abs(C.sigmoid(C.logit(p)) - p) < 1e-9


def test_logit_clamps_the_extremes():
    # Must not blow up on a confident 0.0 or 1.0 forecast.
    assert C.logit(0.0) == C.logit(1e-4)
    assert C.logit(1.0) == C.logit(1.0 - 1e-4)


def test_fit_recovers_the_base_rate_of_a_biased_forecaster():
    # Says 0.4 for 80 events that happened and 20 that did not: the truth is
    # 0.8, so a correct fit has to pull the mean up sharply.
    ps, ys = _biased(n_yes=80, n_no=20, stated=0.4)
    out = C.evaluate(ps, ys)
    assert out["base_rate"] == 0.8
    assert out["mean_p_calibrated"] > out["mean_p_raw"]
    # and it should land near the truth, not merely "higher"
    assert abs(out["mean_p_calibrated"] - 0.8) < 0.1


def test_fit_does_not_move_an_already_calibrated_forecaster():
    # A perfectly calibrated set must come back essentially unchanged; a
    # fitter that always improves its own training loss would ruin it.
    ps, ys = [], []
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        ps += [p] * 20
        ys += [1] * int(p * 20) + [0] * (20 - int(p * 20))
    out = C.evaluate(ps, ys)
    assert abs(out["mean_p_calibrated"] - out["mean_p_raw"]) < 0.05


def test_correction_never_makes_brier_worse():
    ps, ys = _biased(n_yes=30, n_no=20, stated=0.35)
    out = C.evaluate(ps, ys)
    assert out["brier_calibrated"] <= out["brier_raw"]


def test_apply_is_monotonic_in_the_forecast():
    # A better forecast must stay better after correction, or the transform
    # would be inverting the ranking it was asked to preserve.
    a, b = 1.4, 0.8
    raw = [0.2, 0.5, 0.8]
    fixed = C.apply(raw, a, b)
    assert fixed == sorted(fixed)
    assert all(0.0 < v < 1.0 for v in fixed)


def test_identity_when_no_correction_is_wanted():
    assert C.apply([0.1, 0.9], 1.0, 0.0) == pytest.approx([0.1, 0.9])


def test_rejects_a_single_class():
    # With one outcome there is nothing to fit against: any (a, b) reaches
    # zero loss, so the "best" one would be an artefact.
    with pytest.raises(ValueError):
        C.evaluate([0.3, 0.6], [1, 1])


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        C.evaluate([0.3, 0.6], [1])


def test_rejects_non_binary_outcomes():
    with pytest.raises(ValueError):
        C.evaluate([0.3, 0.6], [1, 2])


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        C.evaluate([], [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
