"""Fast deterministic 2D dialog triage before escalating to SlowVlmRescue."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.brain.gather_loop import SessionState
from src.control.touch_harness import TouchHarness
from src.vision.hud import detect_known_dialog, estimate_hp_ratio


def detect_world_map_close(
    frame_bgr: np.ndarray,
    roi_cfg: dict[str, Any] | None = None,
) -> tuple[float, float] | None:
    """Detect accidental full-screen world map/overlay and return normalized close-'X' tap coords."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    fh, fw = frame_bgr.shape[:2]
    if fh < 160 or fw < 320:
        return None

    rois = roi_cfg.get("rois", roi_cfg) if roi_cfg else {}
    hp_roi = rois.get("hp_bar")
    if hp_roi:
        hp = estimate_hp_ratio(frame_bgr, hp_roi)
        if hp is not None and hp > 0.05:
            return None

    left_strip = cv2.cvtColor(
        frame_bgr[int(0.25 * fh) : int(0.70 * fh), : max(4, int(0.09 * fw))],
        cv2.COLOR_BGR2GRAY,
    )
    if float(np.median(left_strip)) >= 45.0:
        return None

    close_roi = rois.get("world_map_close", {"x": 0.916, "y": 0.068})
    cx = int(round(float(close_roi["x"]) * fw))
    cy = int(round(float(close_roi["y"]) * fh))
    r = max(10, int(round(0.015 * fh)))
    sr = r + max(12, int(round(0.018 * fh)))
    sx1, sx2 = max(0, cx - sr), min(fw, cx + sr + 1)
    sy1, sy2 = max(0, cy - sr), min(fh, cy + sr + 1)
    search_gray = cv2.cvtColor(frame_bgr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)

    sz = 2 * r + 1
    if search_gray.shape[0] < sz or search_gray.shape[1] < sz:
        return None

    tmpl = np.zeros((sz, sz), dtype=np.float32)
    cv2.line(tmpl, (3, 3), (sz - 4, sz - 4), 1.0, 2)
    cv2.line(tmpl, (sz - 4, 3), (3, sz - 4), 1.0, 2)

    res = cv2.matchTemplate(search_gray.astype(np.float32), tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if float(score) < 0.44:
        return None

    matched = search_gray[loc[1] : loc[1] + sz, loc[0] : loc[0] + sz]
    if float(np.median(matched)) >= 85.0:
        return None

    tap_x = (sx1 + loc[0] + sz * 0.5) / float(fw)
    tap_y = (sy1 + loc[1] + sz * 0.5) / float(fh)
    return float(tap_x), float(tap_y)


class DialogTriageAction(CustomAction):
    """Handles known deterministic 2D popups/revive/bag-full before calling VLM."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        session: SessionState,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.session = session

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if self.session.stop_requested or context.tasker.stopping:
            self.session.exit_reason = "USER_STOP"
            context.override_next(argv.node_name, ["StopGatherSafely"])
            return CustomAction.RunResult(success=True)

        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)

        try:
            if not ctrl.post_screencap().wait().succeeded:
                context.override_next(argv.node_name, ["SlowVlmRescue"])
                return CustomAction.RunResult(success=True)

            frame = ctrl.cached_image
            h, w = frame.shape[:2]
            touch.sync_dimensions(w, h)

            hit = detect_known_dialog(frame)
            if hit is not None:
                print(
                    f"[DialogTriage] Matched {hit.kind} ({hit.template_name}, score={hit.score:.2f})"
                )
                self.session.dialog_triage_hits += 1
                if hit.kind == "bag_full":
                    self.session.exit_reason = "BAG_FULL"
                    context.override_next(argv.node_name, ["StopGatherSafely"])
                    return CustomAction.RunResult(success=True)

                if hit.tap_norm is not None:
                    touch.tap_norm(hit.tap_norm[0], hit.tap_norm[1])
                    time.sleep(0.5)
                    self.session.consecutive_rescues = 0
                    context.override_next(argv.node_name, ["GatherFieldLoop"])
                    return CustomAction.RunResult(success=True)

            map_close_xy = detect_world_map_close(frame, self.roi_cfg)
            if map_close_xy is not None:
                print(
                    f"[DialogTriage] Dismissing open world map / overlay via X at ({map_close_xy[0]:.3f}, {map_close_xy[1]:.3f})"
                )
                self.session.dialog_triage_hits += 1
                touch.tap_norm(map_close_xy[0], map_close_xy[1])
                time.sleep(0.5)
                self.session.consecutive_rescues = 0
                context.override_next(argv.node_name, ["GatherFieldLoop"])
                return CustomAction.RunResult(success=True)

            # No deterministic 2D dialog found -> hand over to System-2 VLM / detour
            context.override_next(argv.node_name, ["SlowVlmRescue"])
            return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()
