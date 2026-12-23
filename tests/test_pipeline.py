"""Tests of the measures and the learners. An error in the Qini curve would give a wrong
value without an exception.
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
    """Ordering the users by the known effect should give a higher Qini coefficient than a
    random order.
    """
    rng = np.random.default_rng(0)
    data = generate(n=20_000, seed=1)
    oracle_qini = qini_coefficient(data.Y, data.W, data.tau)
    noise_qini = qini_coefficient(data.Y, data.W, rng.normal(size=len(data.Y)))
    assert oracle_qini > noise_qini
    assert oracle_qini > 0


def test_qini_curve_endpoint_matches_overall_incremental_outcome():
    """The last point of the curve includes all the users, so it does not depend on the
    order. It should be equal to the difference between the treated outcomes and the scaled
    control outcomes.
    """
    data = generate(n=2_000, seed=2)
    _, qini = qini_curve(data.Y, data.W, data.tau)
    y1, y0 = data.Y[data.W == 1].sum(), data.Y[data.W == 0].sum()
    n1, n0 = data.W.sum(), (1 - data.W).sum()
    expected_endpoint = y1 - y0 * (n1 / n0)
    assert qini[-1] == pytest.approx(expected_endpoint, rel=1e-6)


def test_qini_coefficient_near_zero_for_uninformative_score():
    """With a constant score, the order has no information and the coefficient should be
    close to zero.
    """
    data = generate(n=20_000, seed=3)
    constant_score = np.zeros(len(data.Y))
    coef = qini_coefficient(data.Y, data.W, constant_score)
    # Divide by the number of users in order to use a relative tolerance.
    assert abs(coef) / len(data.Y) < 0.02
