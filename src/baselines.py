"""Experiments 1-3: majority class, k-NN on colour histograms, HOG + linear SVM.

Hyperparameters (k, C) are chosen on VAL; only the chosen one is run on TEST.

Usage: python -m src.baselines --tag v1 --author B
"""
import argparse
import time

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import CLASSES, REPORTS_DIR
from .data import load_images, load_split
from .features import color_histogram, hog_features
from .knn import KNN
from .metrics import log_experiment, plot_confusion, scores


def timed_predict(fn, X):
    t = time.perf_counter()
    pred = fn(X)
    return pred, (time.perf_counter() - t) * 1000 / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--author", default="B")
    args = ap.parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)

    (tr_p, y_tr, _), (va_p, y_va, _), (te_p, y_te, _) = (
        load_split(args.tag, s) for s in ("train", "val", "test"))
    X_tr, X_va, X_te = load_images(tr_p), load_images(va_p), load_images(te_p)
    print(f"train {len(y_tr)}  val {len(y_va)}  test {len(y_te)}")

    # 1. Majority class -----------------------------------------------------
    majority = np.bincount(y_tr, minlength=len(CLASSES)).argmax()
    s = scores(y_te, np.full_like(y_te, majority))
    v = scores(y_va, np.full_like(y_va, majority))["macro_f1"]
    print(f"[1] majority ({CLASSES[majority]}): {s}")
    log_experiment(id=1, approach="Majority class", what_changed="-", data=args.tag,
                   author=args.author, val_macro_f1=v, ms_per_image=0.0, size_mb=0.0, **s)

    # 2. k-NN on colour histograms (own NumPy implementation) ----------------
    H_tr, H_va, H_te = color_histogram(X_tr), color_histogram(X_va), color_histogram(X_te)
    best_k, best_f1 = None, -1
    for k in (1, 3, 5, 9, 15):
        f1 = scores(y_va, KNN(k).fit(H_tr, y_tr).predict(H_va))["macro_f1"]
        print(f"    k-NN k={k:2d}  val macro-F1={f1:.3f}")
        if f1 > best_f1:
            best_k, best_f1 = k, f1
    knn = KNN(best_k).fit(H_tr, y_tr)
    # time includes feature extraction, like a real prediction would
    pred, ms = timed_predict(lambda X: knn.predict(color_histogram(X)), X_te)
    s = scores(y_te, pred)
    print(f"[2] k-NN colour hist (k={best_k}): {s}")
    plot_confusion(y_te, pred, REPORTS_DIR / f"cm_knn_{args.tag}.png", f"k-NN colour histogram ({args.tag})")
    log_experiment(id=2, approach="k-NN on colour histograms (own NumPy)",
                   what_changed=f"k={best_k} chosen on val", data=args.tag, author=args.author,
                   val_macro_f1=best_f1, ms_per_image=ms,
                   size_mb=H_tr.nbytes / 1e6, **s)

    # 3. HOG + linear SVM -----------------------------------------------------
    G_tr, G_va = hog_features(X_tr), hog_features(X_va)
    scaler = StandardScaler().fit(G_tr)
    best_c, best_f1 = None, -1
    for c in (0.001, 0.01, 0.1, 1.0):
        svm = LinearSVC(C=c, max_iter=5000).fit(scaler.transform(G_tr), y_tr)
        f1 = scores(y_va, svm.predict(scaler.transform(G_va)))["macro_f1"]
        print(f"    SVM C={c:<6}  val macro-F1={f1:.3f}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    svm = LinearSVC(C=best_c, max_iter=5000).fit(scaler.transform(G_tr), y_tr)
    pred, ms = timed_predict(lambda X: svm.predict(scaler.transform(hog_features(X))), X_te)
    s = scores(y_te, pred)
    print(f"[3] HOG + linear SVM (C={best_c}): {s}")
    plot_confusion(y_te, pred, REPORTS_DIR / f"cm_hog_svm_{args.tag}.png", f"HOG + linear SVM ({args.tag})")
    log_experiment(id=3, approach="HOG + linear SVM", what_changed=f"C={best_c} chosen on val",
                   data=args.tag, author=args.author, val_macro_f1=best_f1, ms_per_image=ms,
                   size_mb=svm.coef_.nbytes / 1e6, **s)


if __name__ == "__main__":
    main()
