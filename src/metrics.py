"""Measures for synthetic and real data.

With synthetic data the effect of each user is known, and PEHE measures the error directly.
With real data it is not known. In that case, the Qini curve measures if the users with a
higher predicted effect give a larger increase of the outcome, using only the results of the
groups.
"""
from __future__ import annotations

import numpy as np


def pehe(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Precision in Estimating Heterogeneous Effects. It needs the known effect (tau_true),
    so it is only used with synthetic data.
    """
    return float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))


def qini_curve(y: np.ndarray, w: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order the users by the predicted effect. For each number of users k, compare the
    outcomes of the treated users in the first k with the outcomes of the control users,
    scaled to the size of the treated group.

    Returns (population_fraction, cumulative_incremental_outcome), both of length n.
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
    """Area between the Qini curve and the line of random targeting, from (0, 0) to (1,
    qini[-1]), divided by the number of users. A positive value means that the order is
    better than a random one.
    """
    fractions, qini = qini_curve(y, w, score)
    curve_area = np.trapezoid(qini, fractions)
    diagonal_area = 0.5 * qini[-1]
    return float(curve_area - diagonal_area)
