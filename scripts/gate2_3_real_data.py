"""Gate 2 + 3: classical baseline, then T-learner and X-learner, on real Criteo data.

Target is `visit` (4.7% base rate), not `conversion` (0.29%). This is a deliberate choice,
not the path of least resistance: conversion is the real business objective, but at a 0.29%
base rate the noise in any held-out Qini estimate swamps the signal before any method gets a
fair hearing. Visit is the outcome the uplift-modeling literature on this exact dataset
converges on for the same reason. Conversion is worth a documented attempt regardless -
whether it's usable at all is itself the honest finding, not assumed away.

XGBoost, not sklearn's GradientBoostingRegressor - the same meta-learner classes work with
any sklearn-style regressor, and XGBoost is the only one of the two that finishes on
millions of rows in a reasonable time.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from metalearners import SLearner, TLearner, XLearner
from metrics import qini_coefficient, qini_curve

DATA = Path(__file__).resolve().parent.parent / "data" / "criteo_uplift.parquet"
FEATURES = [f"f{i}" for i in range(12)]
SEED = 0
N_TRAIN = 3_000_000
N_TEST = 1_000_000


def make_model():
    return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=SEED, verbosity=0)


def run(target: str):
    print(f"\n=== target: {target} ===")
    df = pd.read_parquet(DATA)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(df))
    train_idx, test_idx = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_TEST]

    X = df[FEATURES].to_numpy()
    W = df["treatment"].to_numpy()
    Y = df[target].to_numpy().astype(np.float64)

    X_tr, W_tr, Y_tr = X[train_idx], W[train_idx], Y[train_idx]
    X_te, W_te, Y_te = X[test_idx], W[test_idx], Y[test_idx]
    print(f"train n={len(X_tr):,}  test n={len(X_te):,}  "
          f"train base rate={Y_tr.mean():.5f}  test base rate={Y_te.mean():.5f}")

    learners = {
        "S-learner (baseline)": SLearner(make_model),
        "T-learner": TLearner(make_model),
        "X-learner": XLearner(make_model),
    }

    results = {}
    for name, learner in learners.items():
        t0 = time.time()
        learner.fit(X_tr, W_tr, Y_tr)
        tau_hat = learner.predict_tau(X_te)
        qini = qini_coefficient(Y_te, W_te, tau_hat)
        elapsed = time.time() - t0
        results[name] = qini
        print(f"{name:<22} qini_coefficient={qini:>12.2f}   ({elapsed:.0f}s)")

    # A random score is the honest floor: any learner should beat targeting a random subset
    # of the same size, or it isn't adding anything real.
    random_score = rng.normal(size=len(X_te))
    random_qini = qini_coefficient(Y_te, W_te, random_score)
    print(f"{'random targeting':<22} qini_coefficient={random_qini:>12.2f}   (reference floor)")
    results["random"] = random_qini
    return results


if __name__ == "__main__":
    run("visit")
    run("conversion")
