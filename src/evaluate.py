"""Evaluate a saved CNN checkpoint on val + the frozen test set.

Writes to reports/:
  cm_<name>.png               confusion matrix on test
  errors_<name>.jpg           test photos the model got wrong
  threshold_<name>.png        answered-share vs accuracy for each confidence threshold
  robustness_<name>.csv       test accuracy per lighting / condition / phone (if filled in metadata)
And appends one row to experiments.csv.

With --choose-threshold it also picks the confidence threshold on VAL and
saves it next to the model (models/<name>.threshold.json); the app reads it.

Usage:
  python -m src.evaluate --ckpt models/cnn3_aug_v2.pt --tag v2 --choose-threshold --target 0.99
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from .config import CLASSES, NEGATIVE_CLASS, REPORTS_DIR
from .data import load_split
from .inference import load_model, make_preprocess, threshold_path
from .metrics import log_experiment, plot_confusion, scores

NEG = CLASSES.index(NEGATIVE_CLASS)


@torch.no_grad()
def run(model, prep, paths, batch=64):
    probs = []
    for s in range(0, len(paths), batch):
        x = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[s:s + batch]])
        probs.append(torch.softmax(model(x), 1))
    return torch.cat(probs).numpy()


def ms_per_image(model, prep, path, n=30):
    img = Image.open(path).convert("RGB")
    with torch.no_grad():
        model(prep(img).unsqueeze(0))  # warm-up
        t = time.perf_counter()
        for _ in range(n):
            model(prep(img).unsqueeze(0))
    return (time.perf_counter() - t) * 1000 / n


def threshold_table(probs, y):
    """For each threshold: share of photos answered, accuracy on answered,
    and 'dangerous errors' = a WRONG denomination said with confidence."""
    conf, pred = probs.max(1), probs.argmax(1)
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        ans = conf >= t
        wrong_note = ans & (pred != y) & (pred != NEG)
        rows.append({
            "threshold": t,
            "answered": ans.mean(),
            "acc_answered": (pred[ans] == y[ans]).mean() if ans.any() else np.nan,
            "dangerous_error_rate": wrong_note.mean(),
        })
    return pd.DataFrame(rows)


def save_error_grid(paths, y, pred, conf, out, max_n=16):
    wrong = np.where(y != pred)[0][:max_n]
    if len(wrong) == 0:
        return
    tile, cols = 160, 4
    rows = (len(wrong) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, rows * (tile + 30)), "white")
    d = ImageDraw.Draw(grid)
    for k, i in enumerate(wrong):
        r, c = divmod(k, cols)
        grid.paste(Image.open(paths[i]).convert("RGB").resize((tile, tile)), (c * tile, r * (tile + 30) + 30))
        d.text((c * tile + 4, r * (tile + 30) + 2),
               f"true {CLASSES[y[i]]}\npred {CLASSES[pred[i]]} {conf[i]:.2f}", fill="black")
    grid.save(out)


def evaluate_checkpoint(ckpt_path, tag, exp_id="", approach="Own CNN", what="", author="C",
                        choose_threshold=False, target=0.99):
    REPORTS_DIR.mkdir(exist_ok=True)
    name = ckpt_path.stem if hasattr(ckpt_path, "stem") else str(ckpt_path)
    model, ckpt = load_model(ckpt_path)
    prep = make_preprocess(ckpt)

    va_p, y_va, _ = load_split(tag, "val")
    te_p, y_te, te_df = load_split(tag, "test")
    p_va, p_te = run(model, prep, va_p), run(model, prep, te_p)
    pred_va, pred_te = p_va.argmax(1), p_te.argmax(1)

    v = scores(y_va, pred_va)
    s = scores(y_te, pred_te)
    ms = ms_per_image(model, prep, te_p[0])
    size_mb = ckpt_path.stat().st_size / 1e6 if hasattr(ckpt_path, "stat") else float("nan")
    print(f"{name}: val F1 {v['macro_f1']:.3f} | test acc {s['accuracy']:.3f} "
          f"F1 {s['macro_f1']:.3f} | {ms:.1f} ms/img | {size_mb:.2f} MB")

    plot_confusion(y_te, pred_te, REPORTS_DIR / f"cm_{name}.png", f"{name} on test")
    save_error_grid(te_p, y_te, pred_te, p_te.max(1), REPORTS_DIR / f"errors_{name}.jpg")

    # accuracy per recorded condition (lighting, background, condition, phone, side)
    te_df = te_df.assign(correct=(pred_te == y_te))
    parts = []
    for col in ("lighting", "background", "condition", "phone", "side", "member"):
        if col in te_df and te_df[col].notna().any() and (te_df[col].astype(str).str.len() > 0).any():
            g = te_df.groupby(col)["correct"].agg(["mean", "size"]).reset_index()
            g.insert(0, "factor", col)
            parts.append(g.rename(columns={col: "value", "mean": "accuracy", "size": "n"}))
    if parts:
        pd.concat(parts).to_csv(REPORTS_DIR / f"robustness_{name}.csv", index=False)

    notes = ""
    if choose_threshold:
        tv = threshold_table(p_va, y_va)
        ok = tv[tv.acc_answered >= target]
        t = float(ok.threshold.iloc[0]) if len(ok) else float(tv.loc[tv.acc_answered.idxmax(), "threshold"])
        tt = threshold_table(p_te, y_te).set_index("threshold").loc[round(t, 2)]
        info = {"threshold": t, "target_val_accuracy": target,
                "test_answered": float(tt.answered), "test_acc_answered": float(tt.acc_answered),
                "test_dangerous_error_rate": float(tt.dangerous_error_rate)}
        threshold_path(ckpt_path).write_text(json.dumps(info, indent=2))
        notes = (f"threshold {t:.2f}: answers {tt.answered:.0%} of test photos, "
                 f"{tt.acc_answered:.1%} correct, dangerous errors {tt.dangerous_error_rate:.1%}")
        print(notes)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(tv.threshold, tv.answered, label="share answered (val)")
        ax.plot(tv.threshold, tv.acc_answered, label="accuracy on answered (val)")
        ax.plot(tv.threshold, tv.dangerous_error_rate, label="wrong denomination said (val)")
        ax.axvline(t, ls="--", color="grey")
        ax.set_xlabel("confidence threshold")
        ax.legend()
        ax.set_title(f"{name}: chosen threshold {t:.2f}")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"threshold_{name}.png", dpi=150)
        plt.close(fig)

    log_experiment(id=exp_id, approach=approach, what_changed=what, data=tag, author=author,
                   val_macro_f1=v["macro_f1"], ms_per_image=ms, size_mb=size_mb, notes=notes, **s)
    return s


def main():
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exp-id", default="")
    ap.add_argument("--approach", default="Own CNN (final)")
    ap.add_argument("--what", default="final evaluation")
    ap.add_argument("--author", default="C")
    ap.add_argument("--choose-threshold", action="store_true")
    ap.add_argument("--target", type=float, default=0.99,
                    help="required accuracy on answered val photos when choosing the threshold")
    a = ap.parse_args()
    evaluate_checkpoint(Path(a.ckpt), a.tag, a.exp_id, a.approach, a.what, a.author,
                        a.choose_threshold, a.target)


if __name__ == "__main__":
    main()
