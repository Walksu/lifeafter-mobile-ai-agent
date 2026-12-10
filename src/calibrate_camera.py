"""Live camera horizontal sensitivity (px/deg) calibrator for OPPO phone."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.toolkit import Toolkit

from src.common.config import DEVICE_CFG_PATH, GAME_ROI_PATH, crop_norm_roi, load_yaml, save_yaml
from src.common.io_utils import PROJECT_ROOT, imwrite_unicode
from src.vision.minimap import angle_diff_deg, detect_player_arrow, draw_arrow_debug

ADB_PATH = PROJECT_ROOT / "tools" / "platform-tools" / "adb.exe"
LOG_DIR = PROJECT_ROOT / "logs"


def swipe_camera_x(ctrl: AdbController, cx: int, cy: int, dx: int, steps: int = 10) -> None:
    """Smooth horizontal camera swipe using contact=1."""
    ctrl.post_touch_down(cx, cy, contact=1).wait()
    try:
        for i in range(1, steps + 1):
            nx = cx + int(round(dx * (i / steps)))
            ctrl.post_touch_move(nx, cy, contact=1).wait()
            time.sleep(0.012)
    finally:
        ctrl.post_touch_up(contact=1).wait()


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate px_per_deg using minimap arrow")
    parser.add_argument("--swipe-px", type=int, default=120, help="Horizontal swipe pixels per trial")
    parser.add_argument("--trials", type=int, default=3, help="Number of right+left calibration pairs")
    args = parser.parse_args()

    roi_cfg = load_yaml(GAME_ROI_PATH)
    dev_cfg = load_yaml(DEVICE_CFG_PATH)
    mm_roi = roi_cfg["rois"]["minimap"]
    cam_roi = roi_cfg["rois"]["camera_swipe"]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Toolkit.init_option(LOG_DIR)

    devices = Toolkit.find_adb_devices(specified_adb=ADB_PATH)
    if not devices:
        print("[error] No ADB device connected.", file=sys.stderr)
        return 1

    target_serial = dev_cfg["device"].get("serial")
    dev = next((d for d in devices if d.address == target_serial), devices[0])

    ctrl = AdbController(
        adb_path=ADB_PATH,
        address=dev.address,
        screencap_methods=MaaAdbScreencapMethodEnum.MinicapStream,
        input_methods=MaaAdbInputMethodEnum.Maatouch,
        config=dev.config,
    )
    if not ctrl.post_connection().wait().succeeded:
        print("[error] Failed to connect AdbController.", file=sys.stderr)
        return 1

    ctrl.post_screencap().wait()
    frame0 = ctrl.cached_image
    h, w = frame0.shape[:2]
    cx, cy = int(cam_roi["cx"] * w), int(cam_roi["cy"] * h)

    ratios: list[float] = []
    for idx in range(args.trials):
        for direction in (+1, -1):
            dx = direction * args.swipe_px
            ctrl.post_screencap().wait()
            f_before = ctrl.cached_image
            mm_before, _ = crop_norm_roi(f_before, mm_roi)
            est_before = detect_player_arrow(mm_before)

            swipe_camera_x(ctrl, cx, cy, dx)
            time.sleep(0.18)

            ctrl.post_screencap().wait()
            f_after = ctrl.cached_image
            mm_after, _ = crop_norm_roi(f_after, mm_roi)
            est_after = detect_player_arrow(mm_after)

            if idx == 0 and direction == +1:
                imwrite_unicode(LOG_DIR / "calib_arrow_before.png", draw_arrow_debug(mm_before, est_before))
                imwrite_unicode(LOG_DIR / "calib_arrow_after.png", draw_arrow_debug(mm_after, est_after))

            if est_before is None or est_after is None:
                print(f"[trial {idx+1} dir={direction:+d}] Arrow detection failed, skipping.")
                continue

            delta_deg = angle_diff_deg(est_after.angle_deg, est_before.angle_deg)
            print(
                f"[trial {idx+1} dx={dx:+d}px] before={est_before.angle_deg:+.1f}° "
                f"after={est_after.angle_deg:+.1f}° delta={delta_deg:+.1f}°"
            )
            if abs(delta_deg) >= 5.0:
                ratios.append(abs(dx) / abs(delta_deg))

    if not ratios:
        print("[error] No valid calibration samples collected. Check logs/calib_arrow_*.png", file=sys.stderr)
        return 2

    ratios.sort()
    median_px_per_deg = ratios[len(ratios) // 2]
    dev_cfg["camera_calibration"]["px_per_deg"] = round(float(median_px_per_deg), 4)
    dev_cfg["camera_calibration"]["calibrated"] = True
    save_yaml(DEVICE_CFG_PATH, dev_cfg)

    print(f"\n[calibrated] px_per_deg = {median_px_per_deg:.4f} (samples={ratios})")
    print(f"Saved to {DEVICE_CFG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
