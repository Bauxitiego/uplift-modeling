"""Save and load the trained models.

The XGBoost models use the format of the library, and the LogisticRegression of the
X-learner uses skops. The causal forest uses joblib, because skops cannot rebuild its trees.
A joblib file can execute code when it is loaded, and this is explained in the model card.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import skops.io as sio
from xgboost import XGBRegressor

from metalearners import SLearner, TLearner, XLearner


def save_slearner(learner: SLearner, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    learner.model.save_model(str(path / "model.json"))


def load_slearner(path: Path) -> SLearner:
    model = XGBRegressor()
    model.load_model(str(path / "model.json"))
    learner = SLearner(make_model=lambda: XGBRegressor())
    learner.model = model
    return learner


def save_tlearner(learner: TLearner, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    learner.model1.save_model(str(path / "model1.json"))
    learner.model0.save_model(str(path / "model0.json"))


def load_tlearner(path: Path) -> TLearner:
    m1, m0 = XGBRegressor(), XGBRegressor()
    m1.load_model(str(path / "model1.json"))
    m0.load_model(str(path / "model0.json"))
    learner = TLearner(make_model=lambda: XGBRegressor())
    learner.model1, learner.model0 = m1, m0
    return learner


def save_xlearner(learner: XLearner, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    learner.model1.save_model(str(path / "model1.json"))
    learner.model0.save_model(str(path / "model0.json"))
    learner.tau1_model.save_model(str(path / "tau1_model.json"))
    learner.tau0_model.save_model(str(path / "tau0_model.json"))
    sio.dump(learner.propensity_model, path / "propensity_model.skops")


def load_xlearner(path: Path) -> XLearner:
    def load_xgb(name: str) -> XGBRegressor:
        m = XGBRegressor()
        m.load_model(str(path / name))
        return m

    learner = XLearner(make_model=lambda: XGBRegressor())
    learner.model1 = load_xgb("model1.json")
    learner.model0 = load_xgb("model0.json")
    learner.tau1_model = load_xgb("tau1_model.json")
    learner.tau0_model = load_xgb("tau0_model.json")
    trusted = sio.get_untrusted_types(file=path / "propensity_model.skops")
    learner.propensity_model = sio.load(path / "propensity_model.skops", trusted=trusted)
    return learner


def save_causal_forest(cf, path: Path) -> None:
    """Uses joblib, because skops cannot rebuild the trees of econml. The file should only
    be loaded if the source is trusted.
    """
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(cf, path / "causal_forest.joblib")


def load_causal_forest(path: Path):
    return joblib.load(path / "causal_forest.joblib")


def save_metadata(path: Path, metadata: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2))
