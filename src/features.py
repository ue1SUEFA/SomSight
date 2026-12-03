"""Hand-crafted features for the classic baselines."""
import cv2
import numpy as np
from skimage.feature import hog


def color_histogram(images: np.ndarray, bins=(12, 4, 4)) -> np.ndarray:
    """HSV colour histogram per image, L1-normalised. (N,H,W,3) uint8 -> (N, 12*4*4).

    Hue gets most bins because banknotes differ mainly by their dominant hue.
    Black letterbox padding (V == 0) is ignored.
    """
    feats = []
    for img in images:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask = (hsv[..., 2] > 10).astype(np.uint8)
        h = cv2.calcHist([hsv], [0, 1, 2], mask, list(bins), [0, 180, 0, 256, 0, 256])
        h = h.flatten()
        feats.append(h / max(h.sum(), 1.0))
    return np.array(feats, dtype=np.float32)


def hog_features(images: np.ndarray, size=64) -> np.ndarray:
    """HOG on a 64x64 grey copy: describes edges/shapes (portraits, digits, patterns)."""
    feats = []
    for img in images:
        grey = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_RGB2GRAY)
        feats.append(hog(grey, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), feature_vector=True))
    return np.array(feats, dtype=np.float32)
