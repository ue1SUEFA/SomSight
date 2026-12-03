"""Compute per-channel mean/std on the TRAIN split (never on test).

Usage: python -m src.stats --tag v1   -> paste the numbers into config.py
"""
import argparse

from .data import load_images, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    paths, _, _ = load_split(args.tag, "train")
    x = load_images(paths).astype("float32") / 255.0
    mean = x.mean(axis=(0, 1, 2))
    std = x.std(axis=(0, 1, 2))
    print("MEAN =", tuple(round(float(v), 4) for v in mean))
    print("STD  =", tuple(round(float(v), 4) for v in std))


if __name__ == "__main__":
    main()
