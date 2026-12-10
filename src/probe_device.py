"""Phase 0 device probe and screencap latency benchmark for OPPO real phone."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.toolkit import Toolkit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADB_PATH = PROJECT_ROOT / "tools" / "platform-tools" / "adb.exe"
LOG_DIR = PROJECT_ROOT / "logs"


def decode_bitmask(value: int, enum_cls: type) -> list[str]:
    """Decode a MaaFW bitmask integer into human-readable enum names."""
    names: list[str] = []
    for member in enum_cls:
        if member.value > 0 and (value & member.value) == member.value:
            names.append(member.name)
    return names


def benchmark_screencap(
    adb_path: Path,
    address: str,
    screencap_method: int,
    input_methods: int,
    config: dict,
    frames: int,
    warmup: int = 3,
) -> dict:
    """Connect an AdbController with the given screencap method and measure frame latency."""
    ctrl = AdbController(
        adb_path=adb_path,
        address=address,
        screencap_methods=screencap_method,
        input_methods=input_methods,
        config=config,
    )
    conn_job = ctrl.post_connection().wait()
    if not conn_job.succeeded:
        return {"ok": False, "error": "connection_failed"}

    # Warmup frames also initialize controller.resolution
    for _ in range(warmup):
        job = ctrl.post_screencap().wait()
        if not job.succeeded:
            return {"ok": False, "error": "warmup_screencap_failed"}

    latencies_ms: list[float] = []
    last_img: np.ndarray | None = None
    for _ in range(frames):
        t0 = time.perf_counter()
        job = ctrl.post_screencap().wait()
        if not job.succeeded:
            return {"ok": False, "error": "screencap_failed"}
        img = ctrl.cached_image
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        last_img = img

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "ok": True,
        "raw_resolution": ctrl.resolution,
        "scaled_shape": tuple(last_img.shape) if last_img is not None else None,
        "info": ctrl.info,
        "min_ms": round(float(np.min(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "last_img": last_img,
    }


def run_dual_touch_test(adb_path: Path, address: str, config: dict) -> None:
    """Safely verify Maatouch dual-finger concurrent touch (contact=0 and contact=1)."""
    ctrl = AdbController(
        adb_path=adb_path,
        address=address,
        screencap_methods=MaaAdbScreencapMethodEnum.Default,
        input_methods=MaaAdbInputMethodEnum.Maatouch,
        config=config,
    )
    if not ctrl.post_connection().wait().succeeded:
        raise RuntimeError("Failed to connect with Maatouch.")

    # Capture once so scaled dimensions are known
    ctrl.post_screencap().wait()
    img_before = ctrl.cached_image
    h, w = img_before.shape[:2]
    print(f"[touch-test] Working resolution: {w}x{h}, raw: {ctrl.resolution}")
    ok, buf = cv2.imencode(".png", img_before)
    if ok:
        buf.tofile(str(LOG_DIR / "touch_before.png"))

    # Floating joystick sim on left-mid movement zone (contact=0), look swipe on right half (contact=1)
    joy_cx, joy_cy = int(w * 0.15), int(h * 0.58)
    joy_ty = int(h * 0.42)
    look_x0, look_y0 = int(w * 0.62), int(h * 0.42)
    look_x1 = int(w * 0.82)

    try:
        print("[touch-test] contact=0 down (joystick origin) -> wait 30ms -> move up")
        assert ctrl.post_touch_down(joy_cx, joy_cy, contact=0).wait().succeeded
        time.sleep(0.03)
        assert ctrl.post_touch_move(joy_cx, joy_ty, contact=0).wait().succeeded
        time.sleep(0.25)

        print("[touch-test] contact=1 concurrent swipe (camera look)")
        assert ctrl.post_touch_down(look_x0, look_y0, contact=1).wait().succeeded
        for step in range(1, 9):
            nx = int(look_x0 + (look_x1 - look_x0) * (step / 8))
            assert ctrl.post_touch_move(nx, look_y0, contact=1).wait().succeeded
            time.sleep(0.02)
        assert ctrl.post_touch_up(contact=1).wait().succeeded
        time.sleep(0.25)
    finally:
        # Always release both contacts so the game never gets stuck running
        ctrl.post_touch_up(contact=0).wait()
        ctrl.post_touch_up(contact=1).wait()
        print("[touch-test] Released contact=0 and contact=1 safely.")

    time.sleep(0.1)
    ctrl.post_screencap().wait()
    img_after = ctrl.cached_image
    ok2, buf2 = cv2.imencode(".png", img_after)
    if ok2:
        buf2.tofile(str(LOG_DIR / "touch_after.png"))
        print(f"[touch-test] Saved touch_before.png and touch_after.png in {LOG_DIR}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OPPO real-phone MaaFW Phase 0 probe")
    parser.add_argument("--frames", type=int, default=30, help="Frames for default benchmark")
    parser.add_argument("--per-method-frames", type=int, default=10, help="Frames per individual method")
    parser.add_argument("--test-touch", action="store_true", help="Run dual-finger Maatouch test")
    args = parser.parse_args()

    if not ADB_PATH.exists():
        print(f"[error] Portable adb.exe not found at {ADB_PATH}", file=sys.stderr)
        return 1

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Toolkit.init_option(LOG_DIR)

    devices = Toolkit.find_adb_devices(specified_adb=ADB_PATH)
    if not devices:
        print("[error] No ADB devices found. Check USB debugging authorization.", file=sys.stderr)
        return 1

    dev = devices[0]
    print("=== Discovered Device ===")
    print(f"name:              {dev.name}")
    print(f"address:           {dev.address}")
    print(f"adb_path:          {dev.adb_path}")
    print(f"screencap_support: {decode_bitmask(dev.screencap_methods, MaaAdbScreencapMethodEnum)}")
    print(f"input_support:     {decode_bitmask(dev.input_methods, MaaAdbInputMethodEnum)}")
    print(f"config:            {json.dumps(dev.config, ensure_ascii=False)}")

    if args.test_touch:
        run_dual_touch_test(ADB_PATH, dev.address, dev.config)
        return 0

    print(f"\n=== Benchmark: Default Method ({args.frames} frames) ===")
    default_res = benchmark_screencap(
        ADB_PATH,
        dev.address,
        MaaAdbScreencapMethodEnum.Default,
        dev.input_methods,
        dev.config,
        frames=args.frames,
    )
    if not default_res["ok"]:
        print(f"Default benchmark failed: {default_res}")
        return 2

    img = default_res.pop("last_img")
    if img is not None:
        out_path = LOG_DIR / "probe_screen.png"
        ok, buf = cv2.imencode(".png", img)
        if ok:
            buf.tofile(str(out_path))
            print(f"Saved sample screenshot -> {out_path}")
        else:
            print(f"[warn] Failed to encode screenshot for {out_path}")

    print(f"raw_resolution: {default_res['raw_resolution']}")
    print(f"scaled_shape:   {default_res['scaled_shape']}")
    print(
        f"latency (ms):   min={default_res['min_ms']}  p50={default_res['p50_ms']}  "
        f"p95={default_res['p95_ms']}  max={default_res['max_ms']}  mean={default_res['mean_ms']}"
    )
    print(f"controller.info: {json.dumps(default_res['info'], ensure_ascii=False)}")

    print(f"\n=== Benchmark: Individual Screencap Methods ({args.per_method_frames} frames each) ===")
    candidates = [
        MaaAdbScreencapMethodEnum.MinicapStream,
        MaaAdbScreencapMethodEnum.MinicapDirect,
        MaaAdbScreencapMethodEnum.RawByNetcat,
        MaaAdbScreencapMethodEnum.RawWithGzip,
        MaaAdbScreencapMethodEnum.Encode,
    ]
    for method in candidates:
        res = benchmark_screencap(
            ADB_PATH,
            dev.address,
            method.value,
            dev.input_methods,
            dev.config,
            frames=args.per_method_frames,
            warmup=2,
        )
        if res["ok"]:
            print(
                f"  {method.name:<16} -> OK   p50={res['p50_ms']:>6.2f} ms | "
                f"p95={res['p95_ms']:>6.2f} ms | min={res['min_ms']:>6.2f} ms"
            )
        else:
            print(f"  {method.name:<16} -> FAIL ({res['error']})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
