"""Image loading, conversion, and silhouette extraction utilities."""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple


def load_image(path: str, color: bool = True) -> np.ndarray:
    """Load an image from disk. Returns BGR (color) or grayscale."""
    path = str(path)
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def load_images(directory: str, color: bool = True, extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg")) -> List[np.ndarray]:
    """Load all images from a directory, sorted by filename."""
    d = Path(directory)
    paths = sorted(p for p in d.iterdir() if p.suffix.lower() in extensions)
    if not paths:
        raise FileNotFoundError(f"No images found in {directory}")
    return [load_image(str(p), color=color) for p in paths]


def resize(image: np.ndarray, max_dim: int = 800) -> np.ndarray:
    """Resize image so longest dimension <= max_dim, preserving aspect ratio."""
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale. Returns as-is if already single channel."""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def extract_silhouette(image: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Extract binary silhouette from image via grayscale thresholding.

    Returns a uint8 mask: 255 = foreground, 0 = background.
    Assumes dark background or uses Otsu if threshold is 0.
    """
    gray = to_grayscale(image)
    if threshold == 0:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return mask
