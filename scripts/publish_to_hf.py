"""Upload the S-learner and causal forest models to the Hugging Face Hub, with the card in
model_card.md. The T-learner and the X-learner are not published, because they do not
improve on the S-learner.

Usage:
    python scripts/publish_to_hf.py --dry-run
    python scripts/publish_to_hf.py --push
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"
STAGING = ROOT / "hf_model"
REPO = "uplift-modeling"

CARD = """---
license: apache-2.0
library_name: sklearn
tags:
  - causal-inference
  - uplift-modeling
  - heterogeneous-treatment-effects
  - econml
  - xgboost
datasets:
  - criteo/criteo-uplift
---

# Uplift models: S-learner and causal forest

These models estimate which users respond to an advert. They were trained with the
[Criteo uplift dataset](https://huggingface.co/datasets/criteo/criteo-uplift), which contains 13,979,592 rows
from a randomised advertising experiment. The code and the complete results are on
[GitHub](https://github.com/Bauxitiego/uplift-modeling).

Four methods were compared in the project, and two of them are published here. The S-learner is the baseline, and
the causal forest is the only method that improved on it for both outcomes. The T-learner and the X-learner are
not included.

## Results

The methods were compared using the Qini coefficient. A higher value means that the method ranks first the users
who respond more to the advert.

| Method | Visit | Conversion |
|---|---|---|
| S-learner | 2938.00 | 337.96 |
| Causal forest | 2991.39 | 350.78 |
| Random targeting | 188.69 | -7.78 |

Three million rows were used for training and one million for testing, with the same split for all the methods.
The causal forest is 1.8% above the S-learner on visits and 3.8% on conversions. Its training took between 500 s
and 700 s, compared with 4 s for the S-learner.

## Usage

The S-learner is an XGBoost model saved in the format of that library:

```python
from xgboost import XGBRegressor
model = XGBRegressor()
model.load_model("s_learner_visit/model.json")
# effect = prediction with treatment=1 minus prediction with treatment=0
```

The causal forest is saved with `joblib`, because the trees of `econml` cannot be saved with `skops`:

```python
import joblib
cf = joblib.load("causal_forest_visit/causal_forest.joblib")
tau_hat = cf.predict(X).flatten()
```

A `joblib` file can execute code when it is loaded. For this reason, it should only be opened if the source is
trusted.

Each folder has a `metadata.json` file with the size of the split, the seed and the list of features.

## Limitations

Only one dataset and one train and test split were used, and no confidence intervals were calculated. The
difference between the two models is small and could change with another split.

The methods are not new. The S-learner is described by Künzel et al. (2019) and the causal forest by Athey and
Wager (2019).

## License

The code and the weights are under the Apache 2.0 license. The Criteo data is not included here and has its own
terms.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--username", default="Bauxitiego")
    args = ap.parse_args()
    if not (args.push or args.dry_run):
        ap.error("pass --push or --dry-run")

    dirs = sorted(d for d in CHECKPOINTS.iterdir() if d.is_dir())
    if not dirs:
        raise SystemExit(f"no model directories in {CHECKPOINTS}")

    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)
    for d in dirs:
        shutil.copytree(d, STAGING / d.name)
    (STAGING / "README.md").write_text(CARD)

    total = sum(f.stat().st_size for f in STAGING.rglob("*") if f.is_file())
    print(f"staged {len(dirs)} model directories, {total/1e6:.1f} MB, at {STAGING}")

    if args.dry_run:
        print("dry run, not pushing")
        return

    hf = ROOT / ".venv" / "bin" / "hf"
    who = subprocess.run([str(hf), "auth", "whoami"], capture_output=True, text=True)
    if who.returncode != 0:
        raise SystemExit("not logged in. Run: .venv/bin/hf auth login")
    print(who.stdout.strip())

    subprocess.run([str(hf), "repo", "create", REPO, "--repo-type", "model"], check=False)
    subprocess.run([str(hf), "upload", REPO, str(STAGING), ".", "--repo-type", "model"], check=True)
    print(f"\nhttps://huggingface.co/{args.username}/{REPO}")


if __name__ == "__main__":
    main()
