"""Image operations shared by training AND the app.

The bot must prepare a photo exactly the way training did, otherwise the
model sees a different kind of input than it learned on. Keeping these
functions in one place guarantees that.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import IMG_SIZE


def load_rgb(path_or_file) -> Image.Image:
    """Open an image, apply the phone's EXIF rotation, return RGB."""
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def letterbox(img: Image.Image, size: int = IMG_SIZE, fill=(0, 0, 0)) -> Image.Image:
    """Resize keeping the aspect ratio, pad the rest with a solid colour.

    A plain resize would squash a 2:1 banknote into a square and distort
    its patterns; letterboxing keeps the shapes intact.
    """
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def blur_score(img: Image.Image, long_side: int = 512) -> float:
    """Variance of the Laplacian on a downscaled grey copy.

    Sharp photos have many strong edges -> high variance.
    Blurry photos -> low variance. Downscaling first makes the score
    comparable between phones with different resolutions.
    """
    w, h = img.size
    scale = long_side / max(w, h)
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    grey = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())
