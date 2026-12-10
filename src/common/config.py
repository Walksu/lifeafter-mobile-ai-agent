"""Configuration loader/saver for ROI and device calibration YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .io_utils import PROJECT_ROOT

CONFIG_DIR = PROJECT_ROOT / "configs"
GAME_ROI_PATH = CONFIG_DIR / "game_roi.yaml"
DEVICE_CFG_PATH = CONFIG_DIR / "device.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def crop_norm_roi(img, roi_cfg: dict[str, float]):
    """Crop a BGR image using normalized [0.0, 1.0] x1/y1/x2/y2 coordinates."""
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(round(roi_cfg["x1"] * w))))
    y1 = max(0, min(h - 1, int(round(roi_cfg["y1"] * h))))
    x2 = max(x1 + 1, min(w, int(round(roi_cfg["x2"] * w))))
    y2 = max(y1 + 1, min(h, int(round(roi_cfg["y2"] * h))))
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)
