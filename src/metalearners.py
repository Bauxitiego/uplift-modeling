"""S, T and X meta-learners (Kunzel et al. 2019), implemented directly rather than pulled
from an uplift library - the point of this project is understanding what each stage actually
does, not calling a function that already does it.

All three wrap an arbitrary sklearn-style regressor/classifier as the base learner, since
that's the actual "meta" in meta-learner: the strategy for combining base models is what
differs, not the base model itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression


@dataclass
class SLearner:
    """One model, treatment as a feature. Predicts Y under W=1 and W=0 for the same X by
    changing only the treatment column, and takes the difference. The naive approach: if the
    base learner regularizes the treatment column's coefficient toward zero (easy for a
    tree-based model to do implicitly, by rarely splitting on one column among many), the
    S-learner can under-estimate real heterogeneity. Kept as the floor baseline for exactly
    this reason.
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
    """Two separate models, one fit only on treated units, one only on control units. Each
    model never sees the other arm, so it can't implicitly discount the treatment effect the
    way an S-learner's shared model can - but each model also has less data than the S-learner
    (only its own arm), which costs precision when treated/control samples are limited or
    unbalanced.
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
    """Kunzel et al. 2019. Stage 1 is a T-learner. Stage 2 imputes each unit's individual
    treatment effect using the OTHER arm's stage-1 model (treated units: observed Y minus
    what the control model would have predicted; control units: what the treated model would
    have predicted minus observed Y), then fits a model to each imputed-effect set. Stage 3
    blends the two stage-2 models by estimated propensity, so the blend leans on whichever
    stage-2 model was fit on more data in that region of covariate space - the specific fix
    for T-learner's imbalanced-arms weakness.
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
        # g is P(treated). Blend toward the model fit on the arm with MORE data in this
        # region: where treatment is likely (g large), the control-side model (tau0, fit
        # on the smaller control sample there) gets less weight, and vice versa.
        return g * tau0 + (1 - g) * tau1
