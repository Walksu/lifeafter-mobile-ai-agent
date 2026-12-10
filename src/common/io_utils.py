"""Unicode-safe image I/O helpers for Windows paths containing non-ASCII characters."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image from a path that may contain non-ASCII characters."""
    p = Path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {p}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray, ext: str = ".png") -> Path:
    """Write an image to a path that may contain non-ASCII characters."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image for: {p}")
    buf.tofile(str(p))
    return p
