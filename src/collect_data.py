"""Live background dataset collector for OPPO real phone via MaaFW MinicapStream."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.toolkit import Toolkit

from src.common.config import DEVICE_CFG_PATH, GAME_ROI_PATH, crop_norm_roi, load_yaml
from src.common.io_utils import PROJECT_ROOT, imwrite_unicode

ADB_PATH = PROJECT_ROOT / "tools" / "platform-tools" / "adb.exe"
LOG_DIR = PROJECT_ROOT / "logs"
DATASETS_DIR = PROJECT_ROOT / "datasets"


def frame_diff_mad(prev_small: np.ndarray | None, curr_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute normalized mean absolute difference on a tiny 160x72 grayscale thumbnail."""
    small = cv2.resize(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (160, 72), interpolation=cv2.INTER_AREA)
    if prev_small is None:
        return 255.0, small
    mad = float(np.mean(np.abs(small.astype(np.int16) - prev_small.astype(np.int16))))
    return mad, small


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect minimap & interact crops while playing")
    parser.add_argument("--fps", type=float, default=2.5, help="Target capture frequency (Hz)")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to record (0 = until Ctrl+C)")
    parser.add_argument("--min-diff", type=float, default=1.5, help="Skip static frames below this MAD")
    parser.add_argument("--save-full", action="store_true", help="Also save full 1600x720 frames")
    parser.add_argument("--tag", type=str, default="gather", help="Session folder prefix")
    args = parser.parse_args()

    roi_cfg = load_yaml(GAME_ROI_PATH)["rois"]
    dev_cfg = load_yaml(DEVICE_CFG_PATH)["device"]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Toolkit.init_option(LOG_DIR)

    devices = Toolkit.find_adb_devices(specified_adb=ADB_PATH)
    if not devices:
        print("[error] No ADB device connected.", file=sys.stderr)
        return 1

    target_serial = dev_cfg.get("serial")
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

    session_id = f"{args.tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    mm_dir = DATASETS_DIR / "minimap" / session_id
    iz_dir = DATASETS_DIR / "interact" / session_id
    full_dir = DATASETS_DIR / "raw_full" / session_id
    mm_dir.mkdir(parents=True, exist_ok=True)
    iz_dir.mkdir(parents=True, exist_ok=True)
    if args.save_full:
        full_dir.mkdir(parents=True, exist_ok=True)

    interval = 1.0 / max(0.2, args.fps)
    start_t = time.perf_counter()
    prev_small: np.ndarray | None = None
    saved = 0
    skipped = 0

    print(f"[collect] Recording session '{session_id}' at {args.fps:.1f} Hz. Press Ctrl+C to stop.")
    try:
        while True:
            t_loop = time.perf_counter()
            if args.duration > 0 and (t_loop - start_t) >= args.duration:
                break

            if not ctrl.post_screencap().wait().succeeded:
                print("[warn] screencap failed, retrying...")
                time.sleep(0.2)
                continue

            frame = ctrl.cached_image
            mad, small = frame_diff_mad(prev_small, frame)
            if mad < args.min_diff:
                skipped += 1
            else:
                prev_small = small
                saved += 1
                stem = f"{saved:05d}"
                mm_crop, _ = crop_norm_roi(frame, roi_cfg["minimap"])
                iz_crop, _ = crop_norm_roi(frame, roi_cfg["interact_zone"])
                imwrite_unicode(mm_dir / f"mm_{stem}.png", mm_crop)
                imwrite_unicode(iz_dir / f"iz_{stem}.png", iz_crop)
                if args.save_full:
                    imwrite_unicode(full_dir / f"full_{stem}.png", frame)
                if saved % 10 == 0:
                    print(f"[collect] saved={saved}, skipped={skipped}, last_mad={mad:.2f}")

            elapsed = time.perf_counter() - t_loop
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        print("\n[collect] Stopped by user.")

    print(f"[collect] Done. Total saved={saved}, skipped={skipped}.")
    print(f"  minimap -> {mm_dir}")
    print(f"  interact -> {iz_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
