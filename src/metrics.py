"""Two different evaluation regimes, because synthetic and real data can answer different
questions. On synthetic data the true effect is known, so PEHE is a direct error metric. On
real data nobody ever observes both potential outcomes for the same unit - that's the
fundamental problem of causal inference, not a data-quality gap - so there is no per-unit
target to score against. The Qini curve is what the uplift literature uses instead: it
checks whether ranking units by predicted effect actually concentrates the real, aggregate
incremental outcome into the top of the ranking, using only group-level outcomes.
"""
from __future__ import annotations

import numpy as np


def pehe(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Precision in Estimating Heterogeneous Effects. Only usable when tau_true is known,
    which on real data it never is - this is a synthetic-data-only metric, Gate 0's metric."""
    return float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))


def qini_curve(y: np.ndarray, w: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank units by predicted uplift score, descending. At each cutoff, compare the treated
    outcomes actually observed in the top-k against what the control outcomes in the top-k
    would project to if scaled up to the treated group's size - the incremental outcome
    attributable to treating exactly this top-k, estimated without needing individual
    counterfactuals.

    Returns (population_fraction, cumulative_incremental_outcome), both length n.
    """
    order = np.argsort(-score)
    y, w = y[order], w[order]

    cum_y1 = np.cumsum(y * w)
    cum_y0 = np.cumsum(y * (1 - w))
    cum_n1 = np.cumsum(w)
    cum_n0 = np.cumsum(1 - w)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cum_n0 > 0, cum_n1 / np.maximum(cum_n0, 1), 0.0)
    qini = cum_y1 - cum_y0 * ratio

    n = len(y)
    fractions = np.arange(1, n + 1) / n
    return fractions, qini


def qini_coefficient(y: np.ndarray, w: np.ndarray, score: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting diagonal (the line from (0,0) to
    (1, qini[-1])), normalised by population size. Positive means the ranking concentrates
    real incremental outcome better than treating a random subset of the same size would;
    zero or negative means the score carries no useful information about who to target."""
    fractions, qini = qini_curve(y, w, score)
    curve_area = np.trapezoid(qini, fractions)
    diagonal_area = 0.5 * qini[-1]
    return float(curve_area - diagonal_area)
