"""Retrain the two ends of the honest result - S-learner (the baseline nothing beat except
causal forest) and CausalForest (the one method that did) - and save them for publishing.
Same seed, same split as the reported numbers, so what's published matches what's reported.

Skips X-learner and T-learner: they lost to the baseline on both targets, so publishing them
as reusable artifacts would suggest they're worth deploying, which the results say they
aren't. The repo and blog post keep their numbers in the honest record; the model repo
publishes what's actually worth someone loading and using.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from econml.grf import CausalForest
from xgboost import XGBRegressor

from metalearners import SLearner
from metrics import qini_coefficient
from persist import save_causal_forest, save_metadata, save_slearner

DATA = Path(__file__).resolve().parent.parent / "data" / "criteo_uplift.parquet"
OUT = Path(__file__).resolve().parent.parent / "checkpoints"
FEATURES = [f"f{i}" for i in range(12)]
SEED = 0
N_TRAIN = 3_000_000
N_TEST = 1_000_000


def make_xgb():
    return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=SEED, verbosity=0)


def run(target: str):
    print(f"\n=== target: {target} ===", flush=True)
    df = pd.read_parquet(DATA)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(df))
    train_idx, test_idx = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_TEST]

    X = df[FEATURES].to_numpy()
    W = df["treatment"].to_numpy()
    Y = df[target].to_numpy().astype(np.float64)

    X_tr, W_tr, Y_tr = X[train_idx], W[train_idx], Y[train_idx]
    X_te, W_te, Y_te = X[test_idx], W[test_idx], Y[test_idx]

    t0 = time.time()
    s_learner = SLearner(make_xgb).fit(X_tr, W_tr, Y_tr)
    s_qini = qini_coefficient(Y_te, W_te, s_learner.predict_tau(X_te))
    print(f"S-learner   qini={s_qini:.2f}   ({time.time()-t0:.0f}s)", flush=True)
    save_slearner(s_learner, OUT / f"s_learner_{target}")

    t0 = time.time()
    cf = CausalForest(n_estimators=500, min_samples_leaf=50, max_depth=6,
                       n_jobs=-1, random_state=SEED)
    cf.fit(X_tr, W_tr, Y_tr)
    cf_qini = qini_coefficient(Y_te, W_te, cf.predict(X_te).flatten())
    print(f"CausalForest   qini={cf_qini:.2f}   ({time.time()-t0:.0f}s)", flush=True)
    save_causal_forest(cf, OUT / f"causal_forest_{target}")

    save_metadata(OUT / f"s_learner_{target}", {
        "target": target, "qini_coefficient": s_qini, "n_train": N_TRAIN, "n_test": N_TEST,
        "seed": SEED, "features": FEATURES,
    })
    save_metadata(OUT / f"causal_forest_{target}", {
        "target": target, "qini_coefficient": cf_qini, "n_train": N_TRAIN, "n_test": N_TEST,
        "seed": SEED, "features": FEATURES,
    })


if __name__ == "__main__":
    run("visit")
    run("conversion")
