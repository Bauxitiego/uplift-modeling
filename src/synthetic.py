"""Synthetic data with a known treatment effect. It is used to verify that the methods
recover the effect before applying them to real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticData:
    X: np.ndarray       # [n, d] covariates
    W: np.ndarray        # [n] treatment assignment, randomized by construction
    Y: np.ndarray         # [n] observed outcome
    tau: np.ndarray        # [n] known treatment effect of each row


def generate(n: int, d: int = 6, seed: int = 0, noise_sd: float = 0.5) -> SyntheticData:
    """Generate n rows. The treatment effect depends only on the first two covariates. The
    treatment is assigned at random with probability 0.5.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))

    # Outcome without treatment. It is not linear in the first two covariates.
    mu0 = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2

    # Treatment effect. It is large when X0 > 0 and small or negative otherwise. The sigmoid
    # makes it continuous, because a step would be easier to recover with trees.
    tau = 2.0 / (1.0 + np.exp(-3 * X[:, 0])) - 0.5 + 0.3 * X[:, 1]

    W = rng.binomial(1, 0.5, size=n)
    noise = rng.normal(0, noise_sd, size=n)
    Y = mu0 + W * tau + noise

    return SyntheticData(X=X, W=W, Y=Y, tau=tau)
