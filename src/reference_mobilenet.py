"""Experiment 8 - REFERENCE ONLY, REUSED MODEL.

Fine-tunes torchvision's MobileNetV2 with ImageNet weights (not built by
the team). It answers one question: how far is our own CNN from a strong
pretrained network? It is NOT used in the app unless you decide so and
say it clearly in the presentation.

Usage: python -m src.reference_mobilenet --tag v2 --epochs 10
"""
import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision import transforms as T

from .config import CLASSES, MODELS_DIR, SEED
from .data import BanknoteDataset, load_split, train_transform
from .metrics import log_experiment, scores
from .train import predict_loader, set_seed

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-pretrained", action="store_true", help="only for smoke tests")
    ap.add_argument("--author", default="C")
    args = ap.parse_args()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = None if args.no_pretrained else models.MobileNet_V2_Weights.IMAGENET1K_V1
    net = models.mobilenet_v2(weights=weights)
    net.classifier[1] = nn.Linear(net.last_channel, len(CLASSES))
    net.to(device)

    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    dl = {}
    for part, aug in (("train", True), ("val", False), ("test", False)):
        p, y, _ = load_split(args.tag, part)
        dl[part] = DataLoader(BanknoteDataset(p, y, train_transform(aug, norm)),
                              batch_size=args.batch, shuffle=(part == "train"), num_workers=2)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    best, path = -1, MODELS_DIR / "reference_mobilenetv2.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        net.train()
        for x, y in dl["train"]:
            opt.zero_grad()
            loss_fn(net(x.to(device)), y.to(device)).backward()
            opt.step()
        f1 = scores(*predict_loader(net, dl["val"], device))["macro_f1"]
        print(f"epoch {epoch}  val macro-F1 {f1:.3f}")
        if f1 > best:
            best = f1
            torch.save(net.state_dict(), path)

    net.load_state_dict(torch.load(path, map_location=device))
    s = scores(*predict_loader(net, dl["test"], device))
    x = next(iter(dl["test"]))[0][:1].to(device)
    net.eval()
    with torch.no_grad():
        net(x)
        t = time.perf_counter()
        for _ in range(20):
            net(x)
    ms = (time.perf_counter() - t) * 1000 / 20
    print(f"MobileNetV2 reference: {s}  {ms:.1f} ms/img")
    log_experiment(id=8, approach="MobileNetV2 fine-tuned (REUSED, reference only)",
                   what_changed="ImageNet weights" if weights else "random init (smoke test)",
                   data=args.tag, author=args.author, val_macro_f1=best, ms_per_image=ms,
                   size_mb=path.stat().st_size / 1e6, **s)


if __name__ == "__main__":
    main()
