"""Verify that the S, T and X-learners recover a known treatment effect on synthetic data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from synthetic import generate
from metalearners import SLearner, TLearner, XLearner
from metrics import pehe


def make_model():
    return GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)


def main():
    train = generate(n=10_000, seed=1)
    test = generate(n=5_000, seed=2)

    print(f"train n={len(train.X)}  test n={len(test.X)}")
    print(f"true tau on test: mean={test.tau.mean():.3f} std={test.tau.std():.3f} "
          f"range=[{test.tau.min():.3f}, {test.tau.max():.3f}]")
    print()

    learners = {
        "S-learner": SLearner(make_model),
        "T-learner": TLearner(make_model),
        "X-learner": XLearner(make_model),
    }

    print(f"{'learner':<12} {'PEHE':>8} {'corr(tau_hat, tau_true)':>26}")
    for name, learner in learners.items():
        learner.fit(train.X, train.W, train.Y)
        tau_hat = learner.predict_tau(test.X)
        error = pehe(tau_hat, test.tau)
        corr = float(np.corrcoef(tau_hat, test.tau)[0, 1])
        print(f"{name:<12} {error:>8.3f} {corr:>26.3f}")

    # Reference: error of predicting the mean effect for all the users.
    naive = np.full_like(test.tau, train.Y[train.W == 1].mean() - train.Y[train.W == 0].mean())
    print(f"{'ATE-only':<12} {pehe(naive, test.tau):>8.3f} {'n/a (constant)':>26}")


if __name__ == "__main__":
    main()
