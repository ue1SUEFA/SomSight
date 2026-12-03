"""Loading the splits: as NumPy arrays (baselines) or a PyTorch Dataset (CNN)."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import CLASSES, IMG_SIZE, MEAN, PROCESSED_DIR, SPLITS_DIR

CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def split_path(tag: str, part: str):
    """part = train | val | test. The test split is shared by all tags."""
    return SPLITS_DIR / ("test.csv" if part == "test" else f"{tag}_{part}.csv")


def load_split(tag: str, part: str):
    df = pd.read_csv(split_path(tag, part), dtype=str)
    paths = [PROCESSED_DIR / p for p in df["processed"]]
    labels = np.array([CLASS_TO_ID[l] for l in df["label"]])
    return paths, labels, df


def load_images(paths) -> np.ndarray:
    """All images as one uint8 array (N, H, W, 3). Fine for a few thousand 128px images."""
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])


def train_transform(augment: bool, normalize):
    if not augment:
        return T.Compose([T.ToTensor(), normalize])
    return T.Compose([
        # A banknote can be held upside down -> 180 deg is a valid view.
        T.RandomChoice([T.RandomRotation((0, 0)), T.RandomRotation((180, 180))]),
        T.RandomRotation(15),
        T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        T.RandomPerspective(distortion_scale=0.2, p=0.5),
        T.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.3, hue=0.02),
        # No horizontal flip: a mirrored banknote never appears in real life,
        # and mirrored text/numbers would teach the model wrong patterns.
        # Small hue only: colour is one of the main cues between notes.
        T.ToTensor(),
        normalize,
    ])


class BanknoteDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


def make_normalize(mean, std):
    return T.Normalize(mean, std)
