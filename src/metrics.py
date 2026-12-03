"""Metrics and the shared experiment log (experiments.csv)."""
import csv
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import CLASSES, EXPERIMENTS_CSV

LOG_COLUMNS = ["date", "id", "approach", "what_changed", "data", "author",
               "val_macro_f1", "accuracy", "macro_f1", "ms_per_image", "size_mb", "notes"]
# val_macro_f1 is what you SELECT the final model by; accuracy / macro_f1 are
# measured on the frozen TEST set and are what you REPORT.


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro",
                             labels=list(range(len(CLASSES))), zero_division=0),
    }


def log_experiment(**row):
    """Append one row to experiments.csv. Same metric + same test set for every row."""
    new = not EXPERIMENTS_CSV.exists()
    row.setdefault("date", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    for k in ("val_macro_f1", "accuracy", "macro_f1", "ms_per_image", "size_mb"):
        if isinstance(row.get(k), float):
            row[k] = round(row[k], 4)
    with open(EXPERIMENTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def plot_confusion(y_true, y_pred, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm
