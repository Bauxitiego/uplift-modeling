"""Gate 4 (optional): causal forest, via econml rather than reimplemented - honest splitting
and out-of-bag effect estimation are real algorithmic subtleties, not the kind of thing worth
risking a from-scratch bug on when a maintained implementation exists.

Same seed, same train/test split, same targets as gate2_3_real_data.py, so the comparison is
direct rather than approximate.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from econml.grf import CausalForest

from metrics import qini_coefficient

DATA = Path(__file__).resolve().parent.parent / "data" / "criteo_uplift.parquet"
FEATURES = [f"f{i}" for i in range(12)]
SEED = 0
N_TRAIN = 3_000_000
N_TEST = 1_000_000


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

    t0 = time.time()
    cf = CausalForest(n_estimators=500, min_samples_leaf=50, max_depth=6,
                       n_jobs=-1, random_state=SEED)
    cf.fit(X_tr, W_tr, Y_tr)
    tau_hat = cf.predict(X_te).flatten()
    elapsed = time.time() - t0

    qini = qini_coefficient(Y_te, W_te, tau_hat)
    print(f"CausalForest           qini_coefficient={qini:>12.2f}   ({elapsed:.0f}s)")
    return qini


if __name__ == "__main__":
    run("visit")
    run("conversion")
