"""Load a saved SomNet checkpoint and run it on a single image.

Used by src/evaluate.py AND by the app, so the app prepares images exactly
the way the model was evaluated.
"""
import json
from pathlib import Path

import torch
from torchvision import transforms as T

from .imageops import letterbox, load_rgb
from .model import SomNet


def load_model(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SomNet(len(ckpt["classes"]), **ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt


def make_preprocess(ckpt):
    to_tensor = T.Compose([T.ToTensor(), T.Normalize(ckpt["mean"], ckpt["std"])])

    def prep(img):
        # raw photo -> same letterbox as src/preprocess.py -> normalised tensor
        return to_tensor(letterbox(img, ckpt["img_size"]))
    return prep


def threshold_path(ckpt_path) -> Path:
    return Path(ckpt_path).with_suffix(".threshold.json")


def load_threshold(ckpt_path, default=0.0) -> float:
    p = threshold_path(ckpt_path)
    return json.loads(p.read_text())["threshold"] if p.exists() else default


class Predictor:
    """predict(image) -> dict(label, confidence, accepted, probs)."""

    def __init__(self, ckpt_path, device="cpu"):
        self.model, self.ckpt = load_model(ckpt_path, device)
        self.prep = make_preprocess(self.ckpt)
        self.classes = self.ckpt["classes"]
        self.threshold = load_threshold(ckpt_path)
        self.device = device

    @torch.no_grad()
    def predict(self, image) -> dict:
        img = image if hasattr(image, "convert") else load_rgb(image)
        x = self.prep(img.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), 1)[0].cpu()
        conf, idx = probs.max(0)
        return {
            "label": self.classes[int(idx)],
            "confidence": float(conf),
            "accepted": float(conf) >= self.threshold,
            "probs": {c: float(p) for c, p in zip(self.classes, probs)},
        }
