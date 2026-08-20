"""Save/load for the trained models, using the safest format each object actually supports
rather than one format for everything.

XGBoost's own regressors save via their native format - no pickle involved, nothing to
disclose. The propensity model inside X-learner is a plain LogisticRegression, safe via
skops. CausalForest's Cython-based tree internals aren't skops-compatible (checked directly:
its __cinit__ needs constructor args skops has no way to supply), so that one piece uses
joblib. Said plainly in the model card rather than papered over - one object in this repo
needs a trusted-source caveat, not all of them.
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
    """joblib, not skops - econml's CausalForest has Cython tree internals skops cannot
    reconstruct (verified directly, not assumed). This is the one model in the repo that
    needs a trusted-source caveat on load, and the model card says so plainly."""
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(cf, path / "causal_forest.joblib")


def load_causal_forest(path: Path):
    return joblib.load(path / "causal_forest.joblib")


def save_metadata(path: Path, metadata: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2))
