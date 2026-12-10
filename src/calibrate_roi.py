"""Visualize and verify normalized ROIs from configs/game_roi.yaml on sample or live frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.common.config import GAME_ROI_PATH, crop_norm_roi, load_yaml
from src.common.io_utils import PROJECT_ROOT, imread_unicode, imwrite_unicode


def render_roi_overlay(img_path: Path, out_dir: Path) -> None:
    cfg = load_yaml(GAME_ROI_PATH)
    rois = cfg["rois"]
    img = imread_unicode(img_path)
    h, w = img.shape[:2]
    vis = img.copy()

    # Draw minimap box
    mm_crop, (x1, y1, x2, y2) = crop_norm_roi(img, rois["minimap"])
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, "minimap", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    imwrite_unicode(out_dir / "roi_minimap.png", mm_crop)

    # Draw interact_zone box
    iz_crop, (ix1, iy1, ix2, iy2) = crop_norm_roi(img, rois["interact_zone"])
    cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (0, 200, 255), 2)
    cv2.putText(vis, "interact_zone", (ix1, max(18, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    imwrite_unicode(out_dir / "roi_interact.png", iz_crop)

    # Draw joystick origin & push target
    joy = rois["joystick"]
    jcx, jcy = int(joy["cx"] * w), int(joy["cy"] * h)
    jty = int((joy["cy"] - joy["push_radius_y"]) * h)
    cv2.circle(vis, (jcx, jcy), 10, (255, 180, 0), 2)
    cv2.arrowedLine(vis, (jcx, jcy), (jcx, jty), (255, 180, 0), 2, tipLength=0.25)
    cv2.putText(vis, "joystick", (jcx - 30, jcy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)

    # Draw camera swipe safe line
    cam = rois["camera_swipe"]
    ccx, ccy = int(cam["cx"] * w), int(cam["cy"] * h)
    step = int(cam["max_step_px"])
    cv2.line(vis, (ccx - step, ccy), (ccx + step, ccy), (255, 0, 255), 2)
    cv2.circle(vis, (ccx, ccy), 6, (255, 0, 255), -1)
    cv2.putText(vis, "camera_swipe", (ccx - 50, ccy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

    imwrite_unicode(out_dir / "roi_overlay.png", vis)
    print(f"Saved ROI overlay and crops to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify normalized game ROIs")
    parser.add_argument(
        "--image",
        type=Path,
        default=PROJECT_ROOT / "logs" / "probe_screen.png",
        help="Input screenshot path",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "logs",
        help="Output directory for ROI visualizations",
    )
    args = parser.parse_args()
    render_roi_overlay(args.image, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
