"""Build the synthetic ground-truth dataset for publishing - not Criteo's data (not mine to
redistribute, and already published at its source), but the synthetic benchmark this repo
generated for Gate 0. Datasets with a genuinely known individual treatment effect are rare in
this field, since real data never has one by the fundamental problem of causal inference -
this is useful to someone else validating their own meta-learner implementation the same way
Gate 0 validated these ones.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from synthetic import generate

OUT = Path(__file__).resolve().parent.parent / "hf_dataset"
N_TRAIN = 100_000
N_VAL = 20_000


def to_frame(data) -> pd.DataFrame:
    df = pd.DataFrame(data.X, columns=[f"x{i}" for i in range(data.X.shape[1])])
    df["treatment"] = data.W
    df["outcome"] = data.Y
    df["true_cate"] = data.tau
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = to_frame(generate(n=N_TRAIN, seed=1))
    val = to_frame(generate(n=N_VAL, seed=2))
    train.to_parquet(OUT / "train.parquet")
    val.to_parquet(OUT / "validation.parquet")
    print(f"train: {len(train):,} rows, validation: {len(val):,} rows")
    print(f"true_cate range: [{train['true_cate'].min():.3f}, {train['true_cate'].max():.3f}]")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
