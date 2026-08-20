"""Invariants that would otherwise fail silently - a wrong Qini implementation still runs
and still produces a number, it just wouldn't mean what it claims to.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from metrics import pehe, qini_coefficient, qini_curve  # noqa: E402
from synthetic import generate  # noqa: E402


def test_pehe_zero_for_perfect_prediction():
    data = generate(n=500, seed=0)
    assert pehe(data.tau, data.tau) == pytest.approx(0.0, abs=1e-10)


def test_qini_ranking_by_true_effect_beats_random_ranking():
    """The whole point of the metric: a score that actually tracks the true effect should
    concentrate more incremental outcome at the top of the ranking than a score that carries
    no information at all. If this doesn't hold, the metric can't be trusted to judge a real
    model where the true effect isn't available to check against directly."""
    rng = np.random.default_rng(0)
    data = generate(n=20_000, seed=1)
    oracle_qini = qini_coefficient(data.Y, data.W, data.tau)
    noise_qini = qini_coefficient(data.Y, data.W, rng.normal(size=len(data.Y)))
    assert oracle_qini > noise_qini
    assert oracle_qini > 0


def test_qini_curve_endpoint_matches_overall_incremental_outcome():
    """At 100% of the population (any ranking), the curve's last point must equal the
    naive treated-vs-scaled-control outcome gap - the ranking only reorders how the area is
    built, not the totals it's built from."""
    data = generate(n=2_000, seed=2)
    _, qini = qini_curve(data.Y, data.W, data.tau)
    y1, y0 = data.Y[data.W == 1].sum(), data.Y[data.W == 0].sum()
    n1, n0 = data.W.sum(), (1 - data.W).sum()
    expected_endpoint = y1 - y0 * (n1 / n0)
    assert qini[-1] == pytest.approx(expected_endpoint, rel=1e-6)


def test_qini_coefficient_near_zero_for_uninformative_score():
    """A constant score carries no ranking information - every 'top-k' is an arbitrary
    subset, so the curve should track the random-targeting diagonal closely, not show a real
    signal."""
    data = generate(n=20_000, seed=3)
    constant_score = np.zeros(len(data.Y))
    coef = qini_coefficient(data.Y, data.W, constant_score)
    # Normalise by population size for a scale-free tolerance check.
    assert abs(coef) / len(data.Y) < 0.02
