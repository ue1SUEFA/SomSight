"""Build data/metadata.csv from the photo file names in data/raw/.

File name convention (see the data collection protocol):
    {label}_{side}_{member}_{session}_{number}.jpg
    e.g. 50000_front_A_s02_0017.jpg, not_banknote_na_C_s05_0003.jpg

Columns you fill by hand (lighting, background, condition, design, phone)
are kept if metadata.csv already exists.

Usage:  python -m src.make_metadata
"""
import sys

import pandas as pd

from .config import CLASSES, METADATA_CSV, RAW_DIR

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
MANUAL_COLS = ["phone", "lighting", "background", "condition", "design"]


def parse_name(stem: str):
    # rsplit from the right, so labels that contain "_" (not_banknote) still work
    parts = stem.rsplit("_", 4)
    if len(parts) != 5:
        return None
    label, side, member, session, number = parts
    return dict(label=label, side=side, member=member, session=session, number=number)


def main():
    rows, bad = [], []
    for path in sorted(RAW_DIR.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXT:
            continue
        info = parse_name(path.stem)
        if info is None or info["label"] not in CLASSES:
            bad.append(path.relative_to(RAW_DIR))
            continue
        rows.append(dict(file=str(path.relative_to(RAW_DIR)), **info))

    if bad:
        print(f"[!] {len(bad)} files do not follow the naming rule and were skipped:")
        for b in bad[:20]:
            print("    ", b)

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"No valid images found in {RAW_DIR}")

    # Session ids must be unique per member, so "A_s01" and "B_s01" differ.
    df["group"] = df["member"] + "_" + df["session"]

    if METADATA_CSV.exists():
        old = pd.read_csv(METADATA_CSV, dtype=str)
        keep = [c for c in MANUAL_COLS if c in old.columns]
        if keep:
            df = df.merge(old[["file"] + keep], on="file", how="left")
    for c in MANUAL_COLS:
        if c not in df.columns:
            df[c] = ""

    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(METADATA_CSV, index=False)
    print(f"Wrote {len(df)} rows to {METADATA_CSV}")
    print(df.groupby("label").size().reindex(CLASSES, fill_value=0).to_string())


if __name__ == "__main__":
    main()
