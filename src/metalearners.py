"""S, T and X-learners (Künzel et al., 2019).

Each one combines base models with the interface of scikit-learn. The base model is a
parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression


@dataclass
class SLearner:
    """One model with the treatment as a feature. The effect is the difference between the
    predictions with W=1 and W=0. If the base model gives little importance to the treatment
    column, the effect can be underestimated. It is used as the baseline.
    """
    make_model: Callable[[], object]
    model: object = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "SLearner":
        self.model = self.make_model()
        Xw = np.column_stack([X, W])
        self.model.fit(Xw, Y)
        return self

    def predict_tau(self, X: np.ndarray) -> np.ndarray:
        X1 = np.column_stack([X, np.ones(len(X))])
        X0 = np.column_stack([X, np.zeros(len(X))])
        return self.model.predict(X1) - self.model.predict(X0)


@dataclass
class TLearner:
    """One model for the treated users and another one for the control users. Each model is
    trained with less data than the S-learner, which can be a problem when one group is
    small.
    """
    make_model: Callable[[], object]
    model1: object = None
    model0: object = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "TLearner":
        self.model1 = self.make_model().fit(X[W == 1], Y[W == 1])
        self.model0 = self.make_model().fit(X[W == 0], Y[W == 0])
        return self

    def predict_tau(self, X: np.ndarray) -> np.ndarray:
        return self.model1.predict(X) - self.model0.predict(X)


@dataclass
class XLearner:
    """Künzel et al. (2019). The first stage is a T-learner. In the second stage, the effect
    of each user is estimated with the model of the other group, and one model is trained
    with the effects of each group. In the third stage, both models are combined with the
    estimated propensity. This gives more weight to the model based on the larger group.
    """
    make_model: Callable[[], object]
    model1: object = None
    model0: object = None
    tau1_model: object = None
    tau0_model: object = None
    propensity_model: object = None

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "XLearner":
        self.model1 = self.make_model().fit(X[W == 1], Y[W == 1])
        self.model0 = self.make_model().fit(X[W == 0], Y[W == 0])

        d1 = Y[W == 1] - self.model0.predict(X[W == 1])
        d0 = self.model1.predict(X[W == 0]) - Y[W == 0]

        self.tau1_model = clone(self.make_model()).fit(X[W == 1], d1)
        self.tau0_model = clone(self.make_model()).fit(X[W == 0], d0)

        self.propensity_model = LogisticRegression(max_iter=1000).fit(X, W)
        return self

    def predict_tau(self, X: np.ndarray) -> np.ndarray:
        g = self.propensity_model.predict_proba(X)[:, 1]
        tau1 = self.tau1_model.predict(X)
        tau0 = self.tau0_model.predict(X)
        # g is P(treated). When g is large, the model trained with the control users (tau0)
        # has more weight, because its effects were estimated with the outcome model of the
        # treated group, which has more data.
        return g * tau0 + (1 - g) * tau1
