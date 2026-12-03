"""Clean the raw photos and prepare them for the models.

Steps (each one is counted in reports/cleaning_report.txt):
  1. drop files that cannot be opened
  2. drop blurry photos        (variance of Laplacian < --blur-threshold)
  3. drop near-duplicates      (perceptual hash distance <= --dup-distance,
                                compared only within the same class)
  4. fix EXIF rotation, letterbox to IMG_SIZE x IMG_SIZE, save as PNG

Before/after examples for the report go to data/examples/.

Usage:
  python -m src.preprocess --inspect        # look at blur scores first, pick a threshold
  python -m src.preprocess --blur-threshold 60 --dup-distance 4
"""
import argparse
from collections import Counter

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .config import CLASSES, EXAMPLES_DIR, METADATA_CSV, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from .imageops import blur_score, letterbox, load_rgb

try:  # iPhone photos are often .heic
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

CLEAN_CSV = PROCESSED_DIR / "metadata_clean.csv"


def side_by_side(before: Image.Image, after: Image.Image, caption: str) -> Image.Image:
    h = 256
    b = before.copy()
    b.thumbnail((h * 2, h))
    a = after.resize((h, h))
    out = Image.new("RGB", (b.width + a.width + 30, h + 28), "white")
    out.paste(b, (10, 24))
    out.paste(a, (b.width + 20, 24))
    ImageDraw.Draw(out).text((10, 5), caption, fill="black")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blur-threshold", type=float, default=60.0)
    ap.add_argument("--dup-distance", type=int, default=4)
    ap.add_argument("--inspect", action="store_true",
                    help="only print blur-score statistics, write nothing")
    ap.add_argument("--n-examples", type=int, default=6)
    args = ap.parse_args()

    meta = pd.read_csv(METADATA_CSV, dtype=str)
    print(f"{len(meta)} photos in metadata.csv")

    if args.inspect:
        scores = []
        for f in meta["file"]:
            try:
                scores.append(blur_score(load_rgb(RAW_DIR / f)))
            except Exception:
                pass
        q = np.percentile(scores, [1, 5, 10, 25, 50])
        print("Blur score percentiles  1%/5%/10%/25%/50%:", np.round(q, 1))
        print("Open a few photos near each value and choose the threshold "
              "below which photos are really unusable.")
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    reasons = Counter()
    kept_rows, examples = [], {"kept": [], "blurry": [], "duplicate": []}
    hashes: dict[str, list] = {}

    for row in meta.itertuples(index=False):
        src = RAW_DIR / row.file
        try:
            img = load_rgb(src)
        except Exception:
            reasons["unreadable"] += 1
            continue

        score = blur_score(img)
        if score < args.blur_threshold:
            reasons["blurry"] += 1
            if len(examples["blurry"]) < args.n_examples:
                examples["blurry"].append((img, f"REMOVED blurry  score={score:.0f}  {row.file}"))
            continue

        h = imagehash.phash(img)
        seen = hashes.setdefault(row.label, [])
        if any(h - other <= args.dup_distance for other in seen):
            reasons["duplicate"] += 1
            if len(examples["duplicate"]) < args.n_examples:
                examples["duplicate"].append((img, f"REMOVED near-duplicate  {row.file}"))
            continue
        seen.append(h)

        out = letterbox(img)
        dst = PROCESSED_DIR / row.label / (src.stem + ".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst)
        reasons["kept"] += 1
        kept_rows.append({**row._asdict(), "processed": str(dst.relative_to(PROCESSED_DIR)),
                          "blur": round(score, 1)})
        if len(examples["kept"]) < args.n_examples:
            examples["kept"].append((img, out, f"KEPT  {row.file}  ->  {out.size[0]}x{out.size[1]}"))

    pd.DataFrame(kept_rows).to_csv(CLEAN_CSV, index=False)

    for i, (before, after, cap) in enumerate(examples["kept"]):
        side_by_side(before, after, cap).save(EXAMPLES_DIR / f"kept_{i}.jpg")
    for kind in ("blurry", "duplicate"):
        for i, (img, cap) in enumerate(examples[kind]):
            small = img.copy()
            small.thumbnail((512, 256))
            canvas = Image.new("RGB", (small.width + 20, small.height + 28), "white")
            canvas.paste(small, (10, 24))
            ImageDraw.Draw(canvas).text((10, 5), cap, fill="black")
            canvas.save(EXAMPLES_DIR / f"{kind}_{i}.jpg")

    total = len(meta)
    lines = [
        f"Raw photos:            {total}",
        f"Unreadable (removed):  {reasons['unreadable']}",
        f"Blurry (removed):      {reasons['blurry']}   threshold={args.blur_threshold}",
        f"Duplicates (removed):  {reasons['duplicate']}   phash distance<={args.dup_distance}",
        f"Kept:                  {reasons['kept']}  ({reasons['kept'] / max(total, 1):.1%})",
        "",
        "Kept per class:",
        pd.DataFrame(kept_rows).groupby("label").size().reindex(CLASSES, fill_value=0).to_string() if kept_rows else "-",
    ]
    report = "\n".join(lines)
    (REPORTS_DIR / "cleaning_report.txt").write_text(report)
    print(report)
    print(f"\nExamples saved to {EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
