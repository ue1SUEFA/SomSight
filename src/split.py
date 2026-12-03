"""Split the cleaned data into train / val / test BY SESSION, not by photo.

Photos from one session are almost identical (same note, same light, same
table). If some go to train and some to test, the test score is inflated.
So whole sessions (member + session id) go to exactly one split.

The test set is FROZEN the first time it is created: later runs (e.g. after
adding data v2) keep the same test sessions, so every row of the experiment
table is measured on the same test data. Use --refreeze-test only if you
really mean to start over.

Usage:
  python -m src.split --tag v1          # writes data/splits/v1_train.csv, v1_val.csv
  python -m src.split --tag v2          # same test.csv, new train/val
"""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASSES, PROCESSED_DIR, SEED, SPLITS_DIR

CLEAN_CSV = PROCESSED_DIR / "metadata_clean.csv"
TEST_CSV = SPLITS_DIR / "test.csv"


def group_fold(df, n_splits, seed):
    """Return (rest, held_out) with ~1/n_splits of the groups held out."""
    n_groups = df["group"].nunique()
    if n_groups < n_splits:
        raise SystemExit(
            f"Only {n_groups} sessions - need at least {n_splits}. "
            "Collect photos in more separate sessions (different days/places)."
        )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, held_idx = next(sgkf.split(df, df["label"], df["group"]))
    return df.iloc[rest_idx], df.iloc[held_idx]


def summary(name, d):
    counts = d.groupby("label").size().reindex(CLASSES, fill_value=0)
    print(f"{name:5s} {len(d):5d} photos, {d['group'].nunique():3d} sessions | "
          + " ".join(f"{c}:{n}" for c, n in counts.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="data version, e.g. v1 or v2")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--refreeze-test", action="store_true")
    args = ap.parse_args()

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV, dtype=str)

    if TEST_CSV.exists() and not args.refreeze_test:
        test = pd.read_csv(TEST_CSV, dtype=str)
        test_groups = set(test["group"])
        # new photos from a session that is already in test also stay in test
        test = df[df["group"].isin(test_groups)]
        rest = df[~df["group"].isin(test_groups)]
        print(f"Using frozen test set ({len(test_groups)} sessions).")
    else:
        rest, test = group_fold(df, round(1 / args.test_frac), SEED)
        print("Created and froze a new test set.")
    test.to_csv(TEST_CSV, index=False)

    val_share = args.val_frac / (1 - args.test_frac)
    train, val = group_fold(rest, round(1 / val_share), SEED + 1)

    train.to_csv(SPLITS_DIR / f"{args.tag}_train.csv", index=False)
    val.to_csv(SPLITS_DIR / f"{args.tag}_val.csv", index=False)

    assert not set(train["group"]) & set(test["group"]), "session leak train/test"
    assert not set(val["group"]) & set(test["group"]), "session leak val/test"
    assert not set(train["group"]) & set(val["group"]), "session leak train/val"

    summary("train", train)
    summary("val", val)
    summary("test", test)


if __name__ == "__main__":
    main()
