"""Print the comparison table for the slides/report from experiments.csv.

Keeps the latest row per experiment id. Usage: python -m src.make_table
"""
import pandas as pd

from .config import EXPERIMENTS_CSV


def main():
    df = pd.read_csv(EXPERIMENTS_CSV, dtype={"id": str})
    df = df.dropna(subset=["id"]).drop_duplicates("id", keep="last")
    df = df.sort_values("id", key=lambda s: pd.to_numeric(s, errors="coerce"))
    best = df["val_macro_f1"].astype(float).idxmax()
    df["selected"] = ["yes" if i == best else "" for i in df.index]
    cols = ["id", "approach", "what_changed", "data", "val_macro_f1", "accuracy",
            "macro_f1", "ms_per_image", "size_mb", "selected"]
    t = df[cols].copy()
    for c in ("val_macro_f1", "accuracy", "macro_f1", "ms_per_image", "size_mb"):
        t[c] = pd.to_numeric(t[c], errors="coerce").map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    t = t.fillna("").astype(str)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for row in t.itertuples(index=False):
        print("| " + " | ".join(row) + " |")
    print("\n'selected' = highest VAL macro-F1. Check the trade-offs (speed, size) before "
          "you finalise the choice, and explain it on the slide.")


if __name__ == "__main__":
    main()
