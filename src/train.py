"""Train SomNet and save the best checkpoint (by validation macro-F1).

Examples (rows 4-7 of the experiment plan):
  python -m src.train --tag v1 --name cnn3_noaug  --exp-id 4 --what "data v1, no augmentation"
  python -m src.train --tag v1 --name cnn3_aug    --exp-id 5 --augment --what "+ augmentation"
  python -m src.train --tag v2 --name cnn3_aug_v2 --exp-id 6 --augment --what "+ data v2"
  python -m src.train --tag v2 --name cnn4_aug_v2 --exp-id 7 --augment --blocks 4 --lr 3e-4 --what "4 blocks, lr 3e-4"

After training it evaluates on val + the frozen test set and appends a row
to experiments.csv (see src/evaluate.py).
"""
import argparse
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import CLASSES, IMG_SIZE, MEAN, MODELS_DIR, REPORTS_DIR, SEED, STD
from .data import BanknoteDataset, load_split, make_normalize, train_transform
from .metrics import scores
from .model import SomNet, count_parameters


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="data version (v1, v2)")
    ap.add_argument("--name", required=True, help="checkpoint name, saved as models/<name>.pt")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=8, help="early stopping on val macro-F1")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--class-weights", action="store_true", help="weight loss by 1/class frequency")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--exp-id", default="")
    ap.add_argument("--what", default="", help="'what changed' column of the experiment table")
    ap.add_argument("--author", default="C")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    normalize = make_normalize(MEAN, STD)
    tr_p, y_tr, _ = load_split(args.tag, "train")
    va_p, y_va, _ = load_split(args.tag, "val")
    train_ds = BanknoteDataset(tr_p, y_tr, train_transform(args.augment, normalize))
    val_ds = BanknoteDataset(va_p, y_va, train_transform(False, normalize))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    model = SomNet(len(CLASSES), args.blocks, args.width, args.dropout).to(device)
    print(f"device={device}  params={count_parameters(model):,}  train={len(train_ds)}  val={len(val_ds)}")

    weights = None
    if args.class_weights:
        counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(float)
        weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)),
                               dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    ckpt_path = MODELS_DIR / f"{args.name}.pt"
    history, best_f1, bad_epochs = [], -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()

        yt, yp = predict_loader(model, val_dl, device)
        s = scores(yt, yp)
        history.append({"epoch": epoch, "train_loss": total / n, "val_acc": s["accuracy"], "val_f1": s["macro_f1"]})
        flag = ""
        if s["macro_f1"] > best_f1:
            best_f1, bad_epochs, flag = s["macro_f1"], 0, "  * saved"
            torch.save({
                "state_dict": model.state_dict(),
                "arch": {"n_blocks": args.blocks, "width": args.width, "dropout": args.dropout},
                "classes": CLASSES, "mean": MEAN, "std": STD, "img_size": IMG_SIZE,
                "train_args": vars(args), "epoch": epoch, "val_macro_f1": best_f1,
            }, ckpt_path)
        else:
            bad_epochs += 1
        print(f"epoch {epoch:3d}  loss {total / n:.4f}  val acc {s['accuracy']:.3f}  "
              f"val F1 {s['macro_f1']:.3f}{flag}")
        if bad_epochs >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break

    minutes = (time.time() - start) / 60
    hist = pd.DataFrame(history)
    hist.to_csv(REPORTS_DIR / f"history_{args.name}.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(hist.epoch, hist.train_loss, label="train loss", color="tab:blue")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(hist.epoch, hist.val_f1, label="val macro-F1", color="tab:orange")
    ax2.set_ylabel("val macro-F1")
    ax1.set_title(f"{args.name}: {minutes:.1f} min, best val F1 {best_f1:.3f}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"curve_{args.name}.png", dpi=150)
    plt.close(fig)
    print(f"best val macro-F1 {best_f1:.3f}, saved {ckpt_path}  ({minutes:.1f} min)")

    if not args.no_eval:
        from .evaluate import evaluate_checkpoint
        evaluate_checkpoint(ckpt_path, args.tag, exp_id=args.exp_id,
                            approach=f"Own CNN, {args.blocks} blocks",
                            what=args.what or json.dumps({k: v for k, v in vars(args).items()
                                                          if k in ("augment", "lr", "dropout", "width")}),
                            author=args.author, choose_threshold=False)


if __name__ == "__main__":
    main()
