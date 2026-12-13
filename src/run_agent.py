"""Main entrypoint for the MaaFramework Fast/Slow Dual-System Gathering Agent."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from maa.controller import AdbController
from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit

from src.brain.dialog_triage import DialogTriageAction
from src.brain.gather_loop import GatherLoopAction, SessionState
from src.brain.slow_vlm import LocalVlmClient
from src.brain.vlm_rescue import SlowVlmRescueAction
from src.common.config import CONFIG_DIR, DEVICE_CFG_PATH, GAME_ROI_PATH, load_yaml
from src.common.io_utils import PROJECT_ROOT
from src.vision.minimap import detect_player_arrow
from src.vision.yolo_openvino import OpenVinoYoloDetector

ADB_PATH = PROJECT_ROOT / "tools" / "platform-tools" / "adb.exe"
PIPELINE_DIR = PROJECT_ROOT / "assets" / "pipeline"
LOG_DIR = PROJECT_ROOT / "logs"
AGENT_CFG_PATH = CONFIG_DIR / "agent.yaml"


def _load_optional_yolo(model_rel: str, classes: list[str], device: str, imgsz: int, conf: float):
    path = PROJECT_ROOT / model_rel
    if not path.exists():
        return None
    print(f"[agent] Loading OpenVINO model: {path} on {device}")
    return OpenVinoYoloDetector(path, classes, device=device, imgsz=imgsz, conf_thres=conf)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LifeAfter Fast/Slow Gathering Agent")
    parser.add_argument("--dry-run", action="store_true", help="Verify pipeline, models, and 3-frame perception only")
    parser.add_argument("--duration", type=float, default=0.0, help="Stop cleanly after N seconds (0 = unlimited)")
    args = parser.parse_args()

    roi_cfg = load_yaml(GAME_ROI_PATH)
    dev_cfg = load_yaml(DEVICE_CFG_PATH)
    agent_cfg = load_yaml(AGENT_CFG_PATH)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Toolkit.init_option(LOG_DIR)

    devices = Toolkit.find_adb_devices(specified_adb=ADB_PATH)
    if not devices:
        print("[error] No ADB devices found.", file=sys.stderr)
        return 1

    serial = dev_cfg["device"].get("serial")
    dev = next((d for d in devices if d.address == serial), devices[0])

    ctrl = None
    fallback_chain = (
        MaaAdbScreencapMethodEnum.MinicapStream,
        MaaAdbScreencapMethodEnum.MinicapDirect,
        MaaAdbScreencapMethodEnum.MinicapDirect,
        MaaAdbScreencapMethodEnum.RawWithGzip,
    )
    for sc_method in fallback_chain:
        cand = AdbController(
            adb_path=ADB_PATH,
            address=dev.address,
            screencap_methods=sc_method,
            input_methods=MaaAdbInputMethodEnum.Maatouch,
            config=dev.config,
        )
        if cand.post_connection().wait().succeeded:
            ctrl = cand
            if sc_method != MaaAdbScreencapMethodEnum.MinicapStream:
                print(f"[agent] MinicapStream unavailable; using {sc_method.name} fallback.")
            break
    if ctrl is None:
        print("[error] AdbController connection failed.", file=sys.stderr)
        return 1

    # Wake potential in-game power-saving overlay ('省电模式中……') with a neutral center tap
    if not args.dry_run:
        from src.control.touch_harness import TouchHarness

        wake_touch = TouchHarness(ctrl, roi_cfg, dev_cfg)
        if ctrl.post_screencap().wait().succeeded:
            f0 = ctrl.cached_image
            wake_touch.sync_dimensions(f0.shape[1], f0.shape[0])
            wake_touch.tap_norm(0.50, 0.35, hold_ms=40)
            time.sleep(0.25)

    vcfg = agent_cfg["vision"]
    mm_yolo = _load_optional_yolo(
        vcfg["minimap_model"],
        vcfg["minimap_classes"],
        vcfg["openvino_device"],
        int(vcfg["imgsz"]),
        float(vcfg["conf_threshold"]),
    )
    iz_yolo = _load_optional_yolo(
        vcfg["interact_model"],
        vcfg["interact_classes"],
        vcfg["openvino_device"],
        int(vcfg["imgsz"]),
        float(vcfg["conf_threshold"]),
    )
    if mm_yolo is None:
        print("[agent] Minimap YOLO model not found yet; heuristic fallback active if enabled.")

    vlm_cfg = agent_cfg["vlm"]
    vlm = LocalVlmClient(
        base_url=vlm_cfg["base_url"],
        model=vlm_cfg["model"],
        prompt_style=vlm_cfg.get("prompt_style", "ui_tars"),
        timeout_sec=float(vlm_cfg["timeout_sec"]),
    )
    session = SessionState()

    gather_action = GatherLoopAction(roi_cfg, dev_cfg, agent_cfg, session, mm_yolo, iz_yolo)
    triage_action = DialogTriageAction(roi_cfg, dev_cfg, session)
    rescue_action = SlowVlmRescueAction(roi_cfg, dev_cfg, agent_cfg, session, vlm)

    res = Resource()
    if not res.post_pipeline(PIPELINE_DIR).wait().succeeded:
        print(f"[error] Failed to load pipeline from {PIPELINE_DIR}", file=sys.stderr)
        return 1
    assert res.register_custom_action("GatherLoop", gather_action)
    assert res.register_custom_action("DialogTriage", triage_action)
    assert res.register_custom_action("SlowVlmRescue", rescue_action)

    tasker = Tasker()
    if not tasker.bind(res, ctrl) or not tasker.inited:
        print("[error] Failed to bind MaaFW Tasker.", file=sys.stderr)
        return 1

    if args.dry_run:
        from src.common.config import crop_norm_roi

        for i in range(3):
            assert ctrl.post_screencap().wait().succeeded
            frame = ctrl.cached_image
            mm_crop, _ = crop_norm_roi(frame, roi_cfg["rois"]["minimap"])
            iz_crop, _ = crop_norm_roi(frame, roi_cfg["rois"]["interact_zone"])
            arrow = detect_player_arrow(mm_crop)
            target = gather_action._find_nearest_target(mm_crop)
            tap = gather_action._find_interact_tap(iz_crop)
            print(f"[dry-run frame {i+1}] shape={frame.shape} arrow={arrow} target={target} interact={tap}")
        print("[dry-run] All systems initialized cleanly.")
        return 0

    def _handle_sigint(_sig, _frame):
        print("\n[agent] Stopping safely...")
        session.stop_requested = True

    signal.signal(signal.SIGINT, _handle_sigint)
    print(f"[agent] Starting StartGather pipeline (duration={args.duration or 'inf'}s, Ctrl+C to stop)...")
    t_run0 = time.perf_counter()
    job = tasker.post_task("StartGather")
    while not job.done:
        time.sleep(0.5)
        if args.duration > 0 and (time.perf_counter() - t_run0) >= args.duration:
            if not session.stop_requested:
                print(f"\n[agent] Reached duration={args.duration}s, stopping safely...")
                session.stop_requested = True
            # Wait gracefully up to 12s for CustomAction/VLM rescue to exit cleanly without MaaTaskerPostStop crash
            if (time.perf_counter() - t_run0) >= args.duration + 12.0:
                tasker.post_stop()
                break
            continue
        print(
            f"[status] gathered={session.gathered_count} rescues={session.consecutive_rescues} "
            f"fps={session.last_loop_fps:.1f} reason={session.exit_reason or 'running'}"
        )

    job.wait()
    # Save final screenshot for inspection
    if ctrl.post_screencap().wait().succeeded:
        from src.common.io_utils import imwrite_unicode

        imwrite_unicode(LOG_DIR / "live_end_screen.png", ctrl.cached_image)
    print(
        f"[agent] Finished. gathered={session.gathered_count}, flees={session.flee_events}, "
        f"dialog_hits={session.dialog_triage_hits}, "
        f"vlm={session.vlm_successes}/{session.vlm_rescues}, "
        f"detour={session.detour_successes}/{session.detour_rescues}, "
        f"succeeded={job.succeeded}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
