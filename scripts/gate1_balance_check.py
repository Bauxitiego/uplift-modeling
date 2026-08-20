"""Gate 1: is the Criteo data actually randomized, checked directly rather than assumed from
the dataset description.

A randomized treatment assignment means treatment and control groups should look the same on
every covariate on average - any real difference is either an unlucky draw (expected to be
small at 14M rows) or evidence the assignment isn't what it's claimed to be. Standardized
mean difference (SMD) is the standard check: (mean1 - mean0) / pooled_std, with |SMD| > 0.1
conventionally flagged as a real imbalance in the causal inference literature.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parent.parent / "data" / "criteo_uplift.parquet"
FEATURES = [f"f{i}" for i in range(12)]


def standardized_mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled_sd) if pooled_sd > 0 else 0.0


def main():
    df = pd.read_parquet(DATA)
    n = len(df)
    treatment_rate = df["treatment"].mean()
    print(f"n = {n:,}")
    print(f"treatment ratio = {treatment_rate:.4f}")
    print(f"conversion rate = {df['conversion'].mean():.5f}  "
          f"visit rate = {df['visit'].mean():.5f}  exposure rate = {df['exposure'].mean():.5f}")
    print()

    treated = df[df["treatment"] == 1]
    control = df[df["treatment"] == 0]
    print(f"treated n = {len(treated):,}   control n = {len(control):,}")
    print()

    print(f"{'feature':<8} {'mean(treated)':>14} {'mean(control)':>14} {'SMD':>8} {'p-value':>10} {'flag':>6}")
    worst_smd = 0.0
    for f in FEATURES:
        a, b = treated[f].to_numpy(), control[f].to_numpy()
        smd = standardized_mean_diff(a, b)
        # Welch's t-test: does not assume equal variance between arms, the safer default
        # when arm sizes are unequal (85/15 treatment ratio here).
        _, p = stats.ttest_ind(a, b, equal_var=False)
        flag = "IMBAL" if abs(smd) > 0.1 else ""
        worst_smd = max(worst_smd, abs(smd))
        print(f"{f:<8} {a.mean():>14.4f} {b.mean():>14.4f} {smd:>8.4f} {p:>10.2e} {flag:>6}")

    print()
    print(f"worst |SMD| across all 12 features: {worst_smd:.4f}  "
          f"({'PASS, all under 0.1' if worst_smd <= 0.1 else 'FAIL, real imbalance found'})")


if __name__ == "__main__":
    main()
