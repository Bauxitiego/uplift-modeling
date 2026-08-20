"""Synthetic data with a known, closed-form treatment effect.

The only purpose of this module is Gate 0: meta-learners can be fit and produce a plausible-
looking output on any data, treated or not. The single way to know whether they're actually
recovering a real effect, rather than fitting noise, is to check them against a case where
the true effect is known - which is never true on real data, by the nature of the problem.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticData:
    X: np.ndarray       # [n, d] covariates
    W: np.ndarray        # [n] treatment assignment, randomized by construction
    Y: np.ndarray         # [n] observed outcome
    tau: np.ndarray        # [n] TRUE conditional average treatment effect - never available on real data


def generate(n: int, d: int = 6, seed: int = 0, noise_sd: float = 0.5) -> SyntheticData:
    """Only the first two covariates drive the treatment effect; the rest are pure noise
    features the learners have to learn to ignore. This makes Gate 0 a real test: a model
    that just correlates every covariate with outcome will not recover the correct tau(x).

    Treatment is assigned by a fair coin, independent of X - literally randomized, the
    property Gate 1's balance check verifies is also true (not just assumed) on the real
    Criteo data.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))

    # Baseline outcome under control: nonlinear in the first two covariates, so a linear
    # model isn't trivially sufficient even before treatment enters.
    mu0 = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2

    # True heterogeneous effect: positive and large for X0 > 0, near zero or negative
    # otherwise. A sigmoid keeps it smooth rather than a discontinuous step, which is what
    # a tree-based T-learner would recover trivially and would not test anything.
    tau = 2.0 / (1.0 + np.exp(-3 * X[:, 0])) - 0.5 + 0.3 * X[:, 1]

    W = rng.binomial(1, 0.5, size=n)
    noise = rng.normal(0, noise_sd, size=n)
    Y = mu0 + W * tau + noise

    return SyntheticData(X=X, W=W, Y=Y, tau=tau)
