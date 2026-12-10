"""System-1 high-frequency CustomAction for 3D crop gathering in MaaFramework."""

from __future__ import annotations

from functools import lru_cache
import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.common.config import crop_norm_roi
from src.common.io_utils import PROJECT_ROOT, imread_unicode, imwrite_unicode
from src.control.touch_harness import TouchHarness
from src.vision.minimap import angle_diff_deg, detect_player_arrow
from src.vision.yolo_openvino import Detection, OpenVinoYoloDetector

TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"


@dataclass
class SessionState:
    exit_reason: str = ""
    gathered_count: int = 0
    consecutive_rescues: int = 0
    last_loop_fps: float = 0.0


def _heuristic_minimap_targets(mm_bgr: np.ndarray) -> list[tuple[float, float, str]]:
    """Fallback color-blob detector for bright green plant/crop markers inside minimap."""
    h, w = mm_bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)

    # Mask outside center arrow (r > 16px) and inside radar circle (avoiding rim icons)
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist >= 16.0) & (dist <= 0.38 * min(h, w))

    # Bright green resource/herb/crop marker hue range (excludes orange quest/building icons)
    green_mask = cv2.inRange(hsv, np.array([30, 75, 120]), np.array([62, 255, 255]))
    blob_u8 = ((green_mask > 0) & ring).astype(np.uint8) * 255

    num, _, stats, centroids = cv2.connectedComponentsWithStats(blob_u8, connectivity=8)
    targets: list[tuple[float, float, str]] = []
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 18 <= area <= 220:
            tx, ty = centroids[lbl]
            targets.append((float(tx), float(ty), "heuristic_crop"))
    return targets


@lru_cache(maxsize=4)
def _load_gray_template(name: str) -> np.ndarray | None:
    path = TEMPLATES_DIR / name
    if not path.exists():
        return None
    return imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE)


def _detect_gather_button(iz_bgr: np.ndarray) -> tuple[float, float] | None:
    """Detect the '采集' button using box + tight text template matching (zero grass false positives)."""
    btn_tmpl = _load_gray_template("gather_btn.png")
    txt_tmpl = _load_gray_template("gather_text.png")
    if btn_tmpl is None or txt_tmpl is None:
        return None

    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < btn_tmpl.shape[0] or iz_gray.shape[1] < btn_tmpl.shape[1]:
        return None

    res_btn = cv2.matchTemplate(iz_gray, btn_tmpl, cv2.TM_CCOEFF_NORMED)
    _, btn_score, _, btn_loc = cv2.minMaxLoc(res_btn)
    if btn_score < 0.72:
        return None

    bx, by = btn_loc
    bh, bw = btn_tmpl.shape[:2]
    box_patch = iz_gray[by : by + bh, bx : bx + bw]
    res_txt = cv2.matchTemplate(box_patch, txt_tmpl, cv2.TM_CCOEFF_NORMED)
    _, txt_score, _, _ = cv2.minMaxLoc(res_txt)
    if txt_score < 0.62:
        return None

    ih, iw = iz_gray.shape[:2]
    return float((bx + bw * 0.5) / iw), float((by + bh * 0.5) / ih)


def _is_gathering_in_progress(iz_bgr: np.ndarray) -> bool:
    """Return True if the '采集中' progress banner is currently visible."""
    prog_tmpl = _load_gray_template("gather_progress.png")
    if prog_tmpl is None:
        return False
    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < prog_tmpl.shape[0] or iz_gray.shape[1] < prog_tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(iz_gray, prog_tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, _ = cv2.minMaxLoc(res)
    return float(score) >= 0.85


def _detect_tree_banner(iz_bgr: np.ndarray, persimmon_only: bool = False) -> bool:
    """Detect tree/rock target banner ('等级 1'), optionally restricted to '柿子树'."""
    lvl_tmpl = _load_gray_template("level_banner.png")
    if lvl_tmpl is None:
        return False
    iz_gray = cv2.cvtColor(iz_bgr, cv2.COLOR_BGR2GRAY)
    if iz_gray.shape[0] < lvl_tmpl.shape[0] or iz_gray.shape[1] < lvl_tmpl.shape[1]:
        return False
    res = cv2.matchTemplate(iz_gray, lvl_tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, _ = cv2.minMaxLoc(res)
    if float(score) < 0.80:
        return False
    if not persimmon_only:
        return True
    pers_tmpl = _load_gray_template("persimmon_text.png")
    if pers_tmpl is None:
        return False
    res_p = cv2.matchTemplate(iz_gray, pers_tmpl, cv2.TM_CCOEFF_NORMED)
    _, p_score, _, _ = cv2.minMaxLoc(res_p)
    return float(p_score) >= 0.78


class GatherLoopAction(CustomAction):
    """High-frequency System-1 loop: minimap arrow + target -> damped look + joystick -> gather."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: SessionState,
        minimap_yolo: OpenVinoYoloDetector | None = None,
        interact_yolo: OpenVinoYoloDetector | None = None,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.agent_cfg = agent_cfg
        self.session = session
        self.minimap_yolo = minimap_yolo
        self.interact_yolo = interact_yolo

    def _find_nearest_target(self, mm_bgr: np.ndarray) -> tuple[float, float, str] | None:
        h, w = mm_bgr.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        candidates: list[tuple[float, float, str]] = []

        if self.minimap_yolo is not None:
            dets: list[Detection] = self.minimap_yolo.predict(mm_bgr)
            allowed = set(self.agent_cfg["gather"].get("target_classes", []))
            for d in dets:
                if not allowed or d.cls_name in allowed:
                    tx, ty = d.center
                    candidates.append((tx, ty, d.cls_name))
        elif self.agent_cfg["gather"].get("allow_heuristic_fallback", False):
            candidates = _heuristic_minimap_targets(mm_bgr)

        if not candidates:
            return None

        # Ignore markers sitting directly under the center arrow (< 14px) unless no other exists
        far = [c for c in candidates if math.hypot(c[0] - cx, c[1] - cy) >= 14.0]
        pool = far if far else candidates
        return min(pool, key=lambda c: math.hypot(c[0] - cx, c[1] - cy))

    def _find_interact_tap(self, iz_bgr: np.ndarray) -> tuple[float, float] | None:
        iz_roi = self.roi_cfg["rois"]["interact_zone"]
        if self.interact_yolo is not None:
            dets = self.interact_yolo.predict(iz_bgr)
            if dets:
                best = max(dets, key=lambda d: d.conf)
                cx, cy = best.center
                ih, iw = iz_bgr.shape[:2]
                rx, ry = cx / iw, cy / ih
                return (
                    iz_roi["x1"] + rx * (iz_roi["x2"] - iz_roi["x1"]),
                    iz_roi["y1"] + ry * (iz_roi["y2"] - iz_roi["y1"]),
                )
        if self.agent_cfg["gather"].get("allow_heuristic_fallback", False):
            hit = _detect_gather_button(iz_bgr)
            if hit is not None:
                rx, ry = hit
                return (
                    iz_roi["x1"] + rx * (iz_roi["x2"] - iz_roi["x1"]),
                    iz_roi["y1"] + ry * (iz_roi["y2"] - iz_roi["y1"]),
                )
        return None

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)
        gcfg = self.agent_cfg["gather"]
        max_loop_sec = float(gcfg.get("max_session_sec", 180.0))
        stuck_warn_sec = float(gcfg.get("stuck_wiggle_sec", 4.0))
        stuck_rescue_sec = float(gcfg.get("stuck_rescue_sec", 8.5))
        no_target_sec = float(gcfg.get("no_target_timeout_sec", 14.0))
        gather_hold_ms = int(gcfg.get("gather_hold_ms", 80))

        t_start = time.perf_counter()
        last_move_t = t_start
        last_target_t = t_start
        prev_thumb: np.ndarray | None = None
        wiggled = False
        frames = 0

        try:
            while not context.tasker.stopping:
                now = time.perf_counter()
                if (now - t_start) >= max_loop_sec:
                    self.session.exit_reason = "SESSION_SLICE_DONE"
                    context.override_next(argv.node_name, ["GatherFieldLoop"])
                    return CustomAction.RunResult(success=True)

                if not ctrl.post_screencap().wait().succeeded:
                    time.sleep(0.08)
                    continue

                frame = ctrl.cached_image
                fh, fw = frame.shape[:2]
                touch.sync_dimensions(fw, fh)
                frames += 1

                # Motion check for stuck watchdog (check both full frame and minimap terrain)
                mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (120, 54), interpolation=cv2.INTER_AREA)
                if prev_thumb is not None:
                    mad = float(np.mean(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))))
                    if mad >= 1.1:
                        last_move_t = now
                        wiggled = False
                prev_thumb = thumb

                # 1) Check pickable '采集' button first (麻 / 浆果 / 南瓜)
                iz_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["interact_zone"])
                if gcfg.get("enable_pick_crops", True):
                    tap_xy = self._find_interact_tap(iz_crop)
                    if tap_xy is not None:
                        touch.stop_joystick()
                        time.sleep(0.10)
                        print(f"[GatherLoop] Pick button detected at ({tap_xy[0]:.3f}, {tap_xy[1]:.3f}), tapping...")
                        imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)
                        touch.tap_norm(tap_xy[0], tap_xy[1], hold_ms=gather_hold_ms)
                        self.session.gathered_count += 1
                        self.session.consecutive_rescues = 0

                        # Smart wait while '采集中' progress bar is visible
                        wait_deadline = time.perf_counter() + float(gcfg.get("post_gather_wait_sec", 2.8))
                        time.sleep(0.35)
                        while not context.tasker.stopping and time.perf_counter() < wait_deadline:
                            if ctrl.post_screencap().wait().succeeded:
                                iz_now, _ = crop_norm_roi(ctrl.cached_image, self.roi_cfg["rois"]["interact_zone"])
                                if not _is_gathering_in_progress(iz_now):
                                    break
                            time.sleep(0.20)
                        last_move_t = time.perf_counter()
                        last_target_t = last_move_t
                        continue

                # 1b) Check choppable tree/rock banner ('柿子树 等级 1') -> tap fist/axe button
                persimmon_only = bool(gcfg.get("persimmon_only", False))
                if gcfg.get("enable_tree_chop", True) and _detect_tree_banner(iz_crop, persimmon_only=persimmon_only):
                    touch.stop_joystick()
                    time.sleep(0.08)
                    btn_key = "axe_button" if gcfg.get("chop_use_axe_button", False) else "fist_button"
                    chop_btn = self.roi_cfg["rois"][btn_key]
                    taps = int(gcfg.get("chop_taps_per_burst", 4))
                    print(f"[GatherLoop] Persimmon/Tree banner detected! Tapping {btn_key} ({chop_btn['x']}, {chop_btn['y']}) x{taps}")
                    imwrite_unicode(PROJECT_ROOT / "logs" / "live_last_event.png", frame)
                    for _ in range(taps):
                        if context.tasker.stopping:
                            break
                        touch.tap_norm(chop_btn["x"], chop_btn["y"], hold_ms=gather_hold_ms)
                        time.sleep(0.26)
                    self.session.gathered_count += 1
                    self.session.consecutive_rescues = 0
                    last_move_t = time.perf_counter()
                    last_target_t = last_move_t
                    continue

                # 2) Minimap arrow + target check
                arrow = detect_player_arrow(mm_crop)
                target = self._find_nearest_target(mm_crop)

                if arrow is not None and target is not None:
                    last_target_t = now
                    mh, mw = mm_crop.shape[:2]
                    tx, ty, cls_name = target
                    target_deg = math.degrees(math.atan2(tx - mw * 0.5, -(ty - mh * 0.5)))
                    err_deg = angle_diff_deg(target_deg, arrow.angle_deg)
                    if frames % 12 == 1:
                        print(f"[GatherLoop] tracking {cls_name} arrow={arrow.angle_deg:+.0f}° target={target_deg:+.0f}° err={err_deg:+.0f}°")
                    touch.look_delta_deg(err_deg)
                    touch.set_joystick(0.0, -1.0)
                else:
                    # Roam forward while gently panning so new minimap icons enter radar range
                    touch.set_joystick(0.0, -1.0)
                    if frames % 6 == 0:
                        touch.look_delta_deg(18.0)
                    if frames % 10 == 1:
                        print(f"[GatherLoop] roaming (arrow={'ok' if arrow else 'none'}, target={'ok' if target else 'none'})")
                    if (now - last_target_t) >= no_target_sec:
                        self.session.exit_reason = "NO_TARGET_TIMEOUT"
                        context.override_next(argv.node_name, ["SlowVlmRescue"])
                        return CustomAction.RunResult(success=True)

                # 3) Stuck watchdog while trying to move (jump + strafe to climb banks/rocks)
                stuck_elapsed = now - last_move_t
                if stuck_elapsed >= stuck_warn_sec and not wiggled:
                    wiggled = True
                    jmp = self.roi_cfg["rois"].get("jump_button")
                    if jmp:
                        touch.tap_norm(jmp["x"], jmp["y"], hold_ms=60)
                    touch.set_joystick(0.85, -0.55)
                    time.sleep(0.35)
                elif stuck_elapsed >= stuck_rescue_sec:
                    self.session.exit_reason = "STUCK_OBSTACLE"
                    context.override_next(argv.node_name, ["SlowVlmRescue"])
                    return CustomAction.RunResult(success=True)

                self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
        finally:
            touch.release_all()

        return CustomAction.RunResult(success=False)
