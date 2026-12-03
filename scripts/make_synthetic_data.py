"""FAKE data for testing the code only - NOT for the project results.

Draws coloured rectangles with numbers on random backgrounds, named like
real photos, so that every script can be run end-to-end before the real
photos exist. Delete data/raw afterwards:  rm -rf data/raw data/processed data/splits

Usage: python scripts/make_synthetic_data.py --per-session 6
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLASSES, RAW_DIR  # noqa: E402

HUES = {c: (i * 37) % 360 for i, c in enumerate(CLASSES)}


def hsv(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h / 360, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def fake_photo(label, rng):
    W, H = 640, 480
    bg = Image.fromarray((rng.random((H, W, 3)) * 60 + rng.integers(60, 180)).astype("uint8"))
    if label == "not_banknote":
        d = ImageDraw.Draw(bg)
        for _ in range(3):
            x, y = rng.integers(0, W - 100), rng.integers(0, H - 80)
            d.rectangle([x, y, x + rng.integers(60, 250), y + rng.integers(40, 160)],
                        fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
        return bg
    note = Image.new("RGB", (300, 140), hsv(HUES[label], 0.6, 0.85))
    d = ImageDraw.Draw(note)
    d.rectangle([10, 10, 290, 130], outline=hsv(HUES[label], 0.9, 0.4), width=4)
    d.text((30, 50), label, fill="black")
    d.ellipse([200, 30, 270, 110], outline="black", width=3)
    note = note.rotate(float(rng.uniform(-25, 25)) + (180 if rng.random() < 0.3 else 0), expand=True)
    scale = rng.uniform(0.7, 1.6)
    note = note.resize((int(note.width * scale), int(note.height * scale)))
    bg.paste(note, (int(rng.integers(0, max(1, W - note.width))), int(rng.integers(0, max(1, H - note.height)))))
    return bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-session", type=int, default=6)
    ap.add_argument("--sessions", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    random.seed(0)
    n = 0
    for member in "ABCD":
        for s in range(1, args.sessions + 1):
            light = rng.uniform(0.5, 1.2)
            for label in CLASSES:
                for k in range(args.per_session):
                    img = fake_photo(label, rng)
                    img = Image.fromarray(np.clip(np.asarray(img) * light, 0, 255).astype("uint8"))
                    if rng.random() < 0.05:
                        img = img.filter(ImageFilter.GaussianBlur(8))  # some blurry ones
                    side = "na" if label == "not_banknote" else random.choice(["front", "back"])
                    name = f"{label}_{side}_{member}_s{s:02d}_{k:04d}.jpg"
                    out = RAW_DIR / member / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    img.save(out, quality=90)
                    if rng.random() < 0.05:  # an accidental duplicate shot
                        img.save(out.with_name(f"{label}_{side}_{member}_s{s:02d}_{k + 500:04d}.jpg"))
                    n += 1
    print(f"wrote ~{n} fake photos to {RAW_DIR}")


if __name__ == "__main__":
    main()
