"""System-2 Slow VLM Rescue CustomAction with frame-change verification & JSONL metrics."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Callable

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.brain.gather_loop import SessionState
from src.brain.slow_vlm import LocalVlmClient
from src.common.io_utils import PROJECT_ROOT
from src.control.touch_harness import TouchHarness
from src.vision.obstacle import assess_forward_obstacles

METRICS_PATH = PROJECT_ROOT / "logs" / "rescue_metrics.jsonl"


def _sleep_interruptible(duration_sec: float, stop_cb: Callable[[], bool] | None = None, slice_sec: float = 0.15) -> bool:
    """Sleep in short slices; return True if interrupted by stop_cb."""
    deadline = time.perf_counter() + max(0.0, duration_sec)
    while True:
        if stop_cb and stop_cb():
            return True
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return False
        time.sleep(min(slice_sec, rem))


def _thumb_mad(a: np.ndarray, b: np.ndarray) -> float:
    ta = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (120, 54), interpolation=cv2.INTER_AREA)
    tb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (120, 54), interpolation=cv2.INTER_AREA)
    return float(np.mean(np.abs(ta.astype(np.int16) - tb.astype(np.int16))))


class SlowVlmRescueAction(CustomAction):
    """Handles stuck/popup/no-target escalations using local VLM + deterministic fallback."""

    def __init__(
        self,
        roi_cfg: dict[str, Any],
        dev_cfg: dict[str, Any],
        agent_cfg: dict[str, Any],
        session: SessionState,
        vlm: LocalVlmClient,
    ):
        super().__init__()
        self.roi_cfg = roi_cfg
        self.dev_cfg = dev_cfg
        self.agent_cfg = agent_cfg
        self.session = session
        self.vlm = vlm

    def _record_metric(
        self,
        source: str,
        action: str,
        mad: float,
        succeeded: bool,
        reason: str,
    ) -> None:
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "exit_reason": self.session.exit_reason,
            "source": source,
            "action": action,
            "post_mad": round(mad, 3),
            "effective": succeeded,
            "reason": reason,
        }
        with METRICS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if self.session.stop_requested or context.tasker.stopping:
            self.session.exit_reason = "USER_STOP"
            context.override_next(argv.node_name, ["StopGatherSafely"])
            return CustomAction.RunResult(success=True)

        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)
        max_rescues = int(self.agent_cfg["vlm"].get("max_consecutive_rescues", 5))

        self.session.consecutive_rescues += 1
        if self.session.consecutive_rescues > max_rescues:
            print(f"[SlowVlmRescue] Exceeded {max_rescues} consecutive rescues, stopping safely.")
            return CustomAction.RunResult(success=False)

        try:
            if not ctrl.post_screencap().wait().succeeded:
                return CustomAction.RunResult(success=False)

            frame_before = ctrl.cached_image.copy()
            h, w = frame_before.shape[:2]
            touch.sync_dimensions(w, h)

            stop_cb = lambda: bool(self.session.stop_requested or context.tasker.stopping)
            decision = self.vlm.decide(
                frame_before,
                f"exit_reason={self.session.exit_reason}, consecutive_rescues={self.session.consecutive_rescues}",
            )
            if stop_cb():
                self.session.exit_reason = "USER_STOP"
                context.override_next(argv.node_name, ["StopGatherSafely"])
                return CustomAction.RunResult(success=True)

            if decision is None:
                source = "detour"
                action_name = "deterministic_detour"
                reason = "vlm_offline"
                print(
                    f"[SlowVlmRescue] Local VLM offline/unavailable (reason={self.session.exit_reason}); running safe detour."
                )
                self._deterministic_detour(
                    touch,
                    self.roi_cfg,
                    side=1.0 if (self.session.detour_rescues % 2 == 0) else -1.0,
                    frame_bgr=frame_before,
                    stop_cb=stop_cb,
                )
            else:
                source = "vlm"
                action_name = decision.action
                reason = decision.reason
                print(f"[SlowVlmRescue] VLM action={decision.action} reason={decision.reason}")
                if decision.action == "click":
                    touch.tap_norm(decision.x, decision.y)
                elif decision.action == "swipe":
                    touch.swipe_norm(decision.x, decision.y, decision.x2, decision.y2)
                elif decision.action == "back":
                    ctrl.post_click_key(4).wait()
                elif decision.action == "unstuck":
                    self._deterministic_detour(
                        touch,
                        self.roi_cfg,
                        side=1.0 if (self.session.detour_rescues % 2 == 0) else -1.0,
                        frame_bgr=frame_before,
                        stop_cb=stop_cb,
                    )
                elif decision.action == "wait":
                    _sleep_interruptible(1.2, stop_cb)
                elif decision.action == "done":
                    context.override_next(argv.node_name, ["StopGatherSafely"])
                    return CustomAction.RunResult(success=True)

            if _sleep_interruptible(0.55, stop_cb):
                self.session.exit_reason = "USER_STOP"
                context.override_next(argv.node_name, ["StopGatherSafely"])
                return CustomAction.RunResult(success=True)
            mad = 0.0
            if ctrl.post_screencap().wait().succeeded:
                mad = _thumb_mad(frame_before, ctrl.cached_image)
                print(f"[SlowVlmRescue] source={source} post-action frame MAD={mad:.2f}")

            effective = mad >= 2.0
            if source == "vlm":
                self.session.vlm_rescues += 1
                if effective:
                    self.session.vlm_successes += 1
            else:
                self.session.detour_rescues += 1
                if effective:
                    self.session.detour_successes += 1
            self._record_metric(source, action_name, mad, effective, reason)

            if stop_cb():
                self.session.exit_reason = "USER_STOP"
                context.override_next(argv.node_name, ["StopGatherSafely"])
                return CustomAction.RunResult(success=True)
            context.override_next(argv.node_name, ["GatherFieldLoop"])
            return CustomAction.RunResult(success=True)
        finally:
            touch.release_all()

    @staticmethod
    def _deterministic_detour(
        touch: TouchHarness,
        roi_cfg: dict[str, Any],
        side: float = 1.0,
        frame_bgr: np.ndarray | None = None,
        stop_cb: Callable[[], bool] | None = None,
    ) -> None:
        """Back out of any cliff/tree wedge, turn toward clearer corridor, and sprint clear."""
        if frame_bgr is not None:
            obs = assess_forward_obstacles(frame_bgr, None, None)
            left_c, _, right_c = obs.clearance_scores
            if abs(right_c - left_c) >= 0.05:
                side = 1.0 if right_c > left_c else -1.0

        touch.set_joystick(0.0, 1.0)
        if _sleep_interruptible(0.60, stop_cb):
            touch.stop_joystick()
            return
        touch.stop_joystick()
        if _sleep_interruptible(0.08, stop_cb):
            return

        touch.set_joystick(0.0, -0.35)
        for _ in range(5):
            if stop_cb and stop_cb():
                touch.stop_joystick()
                return
            touch.look_delta_deg(75.0 * side)
        touch.stop_joystick()
        if _sleep_interruptible(0.06, stop_cb):
            return

        touch.tap_roi("jump_button", hold_ms=60)
        touch.set_joystick(0.35 * side, -0.94)
        _sleep_interruptible(1.6, stop_cb)
        touch.stop_joystick()
