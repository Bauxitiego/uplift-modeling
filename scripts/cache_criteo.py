"""Pull criteo/criteo-uplift once, cache as a local parquet file. 13.98M rows, ~20s to
generate from the HF dataset builder - fast enough to not need re-fetching per script run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from datasets import load_dataset

OUT = Path(__file__).resolve().parent.parent / "data" / "criteo_uplift.parquet"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("criteo/criteo-uplift", split="train")
    print(f"loaded {len(ds):,} rows")
    ds.to_parquet(str(OUT))
    print(f"cached to {OUT}")


if __name__ == "__main__":
    main()
