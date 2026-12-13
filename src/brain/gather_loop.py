"""System-1 high-frequency CustomAction state-machine orchestrator."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction

from src.brain.combat import CombatHandler, sleep_interruptible
from src.brain.harvester import Harvester
from src.brain.navigator import Navigator
from src.common.config import crop_norm_roi
from src.common.io_utils import imwrite_unicode
from src.control.touch_harness import TouchHarness
from src.vision.combat_and_trunk import CombatState, detect_combat_state, detect_tree_banner
from src.vision.minimap import (
    angle_diff_deg,
    detect_player_arrow,
    minimap_terrain_mad,
    ray_water_ratio,
    wrap_180,
)
from src.vision.obstacle import ForwardObstacleAssessment, assess_forward_obstacles
from src.vision.yolo_openvino import OpenVinoYoloDetector

# Preserve _detect_tree_banner export for tests/callers while delegating to tightened detector
_detect_tree_banner = detect_tree_banner


@dataclass
class SessionState:
    exit_reason: str = ""
    stop_requested: bool = False
    gathered_count: int = 0
    consecutive_rescues: int = 0
    last_loop_fps: float = 0.0
    dialog_triage_hits: int = 0
    flee_events: int = 0
    combat_engagements: int = 0
    combat_kills: int = 0
    vlm_rescues: int = 0
    vlm_successes: int = 0
    detour_rescues: int = 0
    detour_successes: int = 0


class GatherLoopAction(CustomAction):
    """High-frequency System-1 loop: obstacle-aware navigation + IBVS chop + active combat."""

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

        self.combat = CombatHandler(roi_cfg, agent_cfg, session)
        self.harvester = Harvester(roi_cfg, agent_cfg, session, interact_yolo)
        self.navigator = Navigator(roi_cfg, agent_cfg, minimap_yolo)

    def _should_stop(self, context: Context) -> bool:
        return bool(context.tasker.stopping or self.session.stop_requested)

    def _find_nearest_target(
        self,
        mm_bgr: np.ndarray,
        prev_target: tuple[float, float] | None = None,
        blocked_bearing_deg: float | None = None,
        blocked_bearings: list[float] | None = None,
    ) -> tuple[float, float, str] | None:
        return self.navigator.find_nearest_target(
            mm_bgr,
            prev_target=prev_target,
            blocked_bearing_deg=blocked_bearing_deg,
            blocked_bearings=blocked_bearings,
        )

    def _find_interact_tap(self, iz_bgr: np.ndarray) -> tuple[float, float] | None:
        return self.harvester.find_interact_tap(iz_bgr)

    def _is_active_threat(self, c_state: CombatState, hp_critical_thres: float) -> bool:
        return self.combat.is_active_threat(c_state, hp_critical_thres)

    def _handle_combat(
        self,
        context: Context,
        ctrl: Any,
        touch: TouchHarness,
        initial_frame: np.ndarray,
        initial_state: CombatState,
        hp_history: deque[tuple[float, float]],
        expected_angle: float | None,
    ) -> tuple[str, float | None]:
        return self.combat.handle_combat(
            ctrl,
            touch,
            initial_frame,
            initial_state,
            hp_history,
            expected_angle,
            stop_cb=lambda: self._should_stop(context),
            log_image_cb=imwrite_unicode,
        )

    def _exit_node(self, context: Context, argv: CustomAction.RunArg, reason: str, next_node: str) -> CustomAction.RunResult:
        self.session.exit_reason = reason
        context.override_next(argv.node_name, [next_node])
        return CustomAction.RunResult(success=True)

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        ctrl = context.tasker.controller
        touch = TouchHarness(ctrl, self.roi_cfg, self.dev_cfg)
        gcfg = self.agent_cfg["gather"]
        ccfg = self.agent_cfg.get("combat", {})
        stop_cb = lambda: self._should_stop(context)

        max_loop_sec = float(gcfg.get("max_session_sec", 180.0))
        mm_mad_thres = float(gcfg.get("minimap_stuck_mad", 1.8))
        stuck_warn_sec = float(gcfg.get("stuck_wiggle_sec", 4.0))
        stuck_rescue_sec = float(gcfg.get("stuck_rescue_sec", 8.5))
        no_target_sec = float(gcfg.get("no_target_timeout_sec", 14.0))
        gather_hold_ms = int(gcfg.get("gather_hold_ms", 85))
        enable_obs_avoid = bool(gcfg.get("enable_obstacle_avoidance", True))
        blocked_sector_sec = float(gcfg.get("blocked_sector_sec", 25.0))
        dispersal_walk_sec = float(gcfg.get("dispersal_walk_sec", 2.8))
        hp_critical_thres = float(ccfg.get("hp_critical_flee_threshold", 0.25))

        t_start = time.perf_counter()
        last_move_t = last_target_t = last_dispersal_t = progress_anchor_t = anchor_mm_t = t_start
        last_jump_t = last_close_t = close_engage_start = prev_target_t = blind_commit_start = 0.0
        prev_target_xy: tuple[float, float] | None = None
        prev_target_dist = progress_anchor_dist = 999.0
        blocked_sectors: list[tuple[float, float]] = []
        obstacle_streak = frames = 0
        bypass_side = 1.0
        anchor_mm: np.ndarray | None = None
        expected_angle: float | None = None
        hp_history: deque[tuple[float, float]] = deque()
        wiggled = False
        pending_combat: tuple[CombatState, np.ndarray] | None = None

        try:
            while not self._should_stop(context):
                now = time.perf_counter()
                if (now - t_start) >= max_loop_sec:
                    return self._exit_node(context, argv, "SESSION_SLICE_DONE", "GatherFieldLoop")

                if pending_combat is not None:
                    c_state, frame = pending_combat
                    pending_combat = None
                    mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                else:
                    if not ctrl.post_screencap().wait().succeeded:
                        time.sleep(0.08)
                        continue
                    frame = ctrl.cached_image
                    touch.sync_dimensions(frame.shape[1], frame.shape[0])
                    frames += 1
                    mm_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["minimap"])
                    c_state = detect_combat_state(
                        frame, mm_crop, self.roi_cfg, hp_history, now=now, expected_angle_deg=expected_angle
                    )

                # 0) Active Combat / HP-drop check
                if c_state.status == "DEAD":
                    return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                if self.combat.is_active_threat(c_state, hp_critical_thres):
                    outcome, expected_angle = self._handle_combat(
                        context, ctrl, touch, frame, c_state, hp_history, expected_angle
                    )
                    if outcome == "STOP":
                        break
                    if outcome == "DEAD":
                        return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                    last_move_t = last_target_t = time.perf_counter()
                    anchor_mm = None
                    obstacle_streak = 0
                    continue

                # 1) Minimap terrain-ring displacement check over 0.9s window
                if anchor_mm is None:
                    anchor_mm, anchor_mm_t = mm_crop.copy(), now
                elif (now - anchor_mm_t) >= 0.90:
                    ring_mad = minimap_terrain_mad(anchor_mm, mm_crop)
                    anchor_mm, anchor_mm_t = mm_crop.copy(), now
                    if ring_mad >= mm_mad_thres:
                        last_move_t, wiggled = now, False

                # 2) Pickable '采集' crops
                iz_crop, _ = crop_norm_roi(frame, self.roi_cfg["rois"]["interact_zone"])
                if gcfg.get("enable_pick_crops", True):
                    tap_xy = self.harvester.find_interact_tap(iz_crop)
                    if tap_xy is not None:
                        res, c_wait, f_wait = self.harvester.pick_crop_and_wait(
                            ctrl, touch, frame, tap_xy, hp_history, hp_critical_thres, self.combat, stop_cb
                        )
                        if res == "STOP":
                            break
                        if res == "COMBAT" and c_wait is not None and f_wait is not None:
                            pending_combat = (c_wait, f_wait)
                        last_move_t = last_target_t = time.perf_counter()
                        anchor_mm = None
                        continue

                # 2b) Choppable tree banner ('柿子树 等级')
                persimmon_only = bool(gcfg.get("persimmon_only", False))
                if gcfg.get("enable_tree_chop", True) and detect_tree_banner(iz_crop, persimmon_only=persimmon_only):
                    chop_res, chop_combat, chop_frame = self.harvester.chop_tree_burst(
                        ctrl, touch, frame, hp_history, hp_critical_thres, persimmon_only, gather_hold_ms, self.combat, stop_cb
                    )
                    if chop_res == "DEAD":
                        return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                    if chop_res == "COMBAT" and chop_combat is not None and chop_frame is not None:
                        pending_combat = (chop_combat, chop_frame)
                        continue
                    if chop_res == "FELLED":
                        self.session.gathered_count += 1
                    self.session.consecutive_rescues = 0
                    last_move_t = last_target_t = progress_anchor_t = time.perf_counter()
                    last_close_t = close_engage_start = blind_commit_start = 0.0
                    prev_target_xy = anchor_mm = None
                    prev_target_dist = progress_anchor_dist = 999.0
                    obstacle_streak = 0
                    continue

                # 3) Minimap arrow + blocked sector memory + obstacle assessment
                blocked_sectors = [(b, exp) for b, exp in blocked_sectors if exp > now]
                arrow = detect_player_arrow(mm_crop, expected_angle_deg=expected_angle, window_deg=45.0)
                active_prev = prev_target_xy if (now - prev_target_t) <= 1.2 else None
                target = self.navigator.find_nearest_target(
                    mm_crop, prev_target=active_prev, blocked_bearings=[b for b, _ in blocked_sectors]
                )

                if (
                    target is not None
                    and prev_target_xy is not None
                    and prev_target_dist <= 15.0
                    and (now - prev_target_t) <= 2.2
                    and math.hypot(target[0] - prev_target_xy[0], target[1] - prev_target_xy[1]) > 22.0
                ):
                    if blind_commit_start <= 0.0:
                        blind_commit_start = now
                    if (now - blind_commit_start) <= 2.2:
                        target = None
                    else:
                        prev_target_xy, prev_target_dist, blind_commit_start = None, 999.0, 0.0
                elif target is not None:
                    blind_commit_start = 0.0

                heading_now = arrow.angle_deg if arrow is not None else expected_angle
                obs: ForwardObstacleAssessment | None = (
                    assess_forward_obstacles(frame, mm_crop, heading_now) if enable_obs_avoid else None
                )
                if obs is not None and obs.should_jump and (now - last_jump_t) >= 1.4:
                    touch.tap_roi("jump_button", hold_ms=60)
                    last_jump_t = now

                if arrow is not None and target is not None:
                    last_target_t, prev_target_t = now, now
                    mh, mw = mm_crop.shape[:2]
                    tx, ty, cls_name = target
                    dist_px = math.hypot(tx - mw * 0.5, ty - mh * 0.5)
                    prev_target_xy, prev_target_dist = (tx, ty), dist_px
                    target_deg = math.degrees(math.atan2(tx - mw * 0.5, -(ty - mh * 0.5)))
                    err_deg = angle_diff_deg(target_deg, arrow.angle_deg)

                    if dist_px <= 15.0 and abs(err_deg) <= 25.0:
                        last_close_t = now

                    if dist_px <= 14.0:
                        if close_engage_start <= 0.0:
                            close_engage_start = now
                        elif (now - close_engage_start) >= 8.5:
                            print(f"[GatherLoop] Close-range target unharvestable after 8.5s; blocking bearing {target_deg:+.0f}° and dispersing.")
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            disp_res, expected_angle, disp_c, disp_f = self.navigator.wide_dispersal_walk(
                                ctrl, touch, frame, mm_crop, arrow.angle_deg, dispersal_walk_sec,
                                hp_history, hp_critical_thres, self.combat, stop_cb, preferred_turn_deg=125.0 * bypass_side,
                            )
                            bypass_side *= -1.0
                            close_engage_start = last_close_t = blind_commit_start = 0.0
                            prev_target_xy, prev_target_dist, progress_anchor_dist = None, 999.0, 999.0
                            progress_anchor_t = last_dispersal_t = last_move_t = time.perf_counter()
                            anchor_mm = None
                            if disp_res == "STOP":
                                break
                            if disp_res == "DEAD":
                                return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                            if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                                pending_combat = (disp_c, disp_f)
                            continue
                    else:
                        close_engage_start = 0.0

                    if dist_px > 14.0:
                        if dist_px <= progress_anchor_dist - 2.5 or (now - progress_anchor_t) > 10.0:
                            progress_anchor_dist, progress_anchor_t = dist_px, now
                        stalled = (now - progress_anchor_t) >= 4.5
                        approaching_clear_tree = (dist_px <= 20.0) and (abs(err_deg) <= 35.0)
                        obs_blocking = obs is not None and (
                            obs.water_ahead
                            or (obs.cliff_or_wall and not approaching_clear_tree)
                            or ((not approaching_clear_tree) and obs.center_blocked and obs.clearance_scores[1] < 0.42)
                        )
                        obstacle_streak = (obstacle_streak + 1) if obs_blocking else 0

                        if stalled or obstacle_streak >= 6:
                            print(f"[GatherLoop] Obstacle/stall on bearing {target_deg:+.0f}° (dist={dist_px:.0f}px, streak={obstacle_streak}); marking blocked for {blocked_sector_sec:.0f}s.")
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            turn_hint = obs.recommended_turn_deg if (obs and abs(obs.recommended_turn_deg) >= 20.0) else (105.0 * bypass_side)
                            bypass_side *= -1.0
                            disp_res, expected_angle, disp_c, disp_f = self.navigator.wide_dispersal_walk(
                                ctrl, touch, frame, mm_crop, arrow.angle_deg,
                                dispersal_walk_sec if len(blocked_sectors) >= 2 else min(1.8, dispersal_walk_sec),
                                hp_history, hp_critical_thres, self.combat, stop_cb, preferred_turn_deg=turn_hint,
                            )
                            obstacle_streak = 0
                            prev_target_xy, prev_target_dist, progress_anchor_dist = None, 999.0, 999.0
                            progress_anchor_t = last_dispersal_t = last_move_t = time.perf_counter()
                            anchor_mm = None
                            if disp_res == "STOP":
                                break
                            if disp_res == "DEAD":
                                return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                            if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                                pending_combat = (disp_c, disp_f)
                            continue

                        if obs_blocking and obs is not None:
                            steer_deg = obs.recommended_turn_deg or (40.0 * bypass_side)
                            side = 1.0 if steer_deg >= 0 else -1.0
                            turned = touch.look_delta_deg(steer_deg, fine=abs(steer_deg) < 16.0)
                            expected_angle = wrap_180(arrow.angle_deg + turned)
                            touch.set_joystick(0.38 * side, -0.90)
                            if frames % 4 == 1:
                                print(f"[GatherLoop] Proactive obstacle steer {steer_deg:+.0f}° (water={obs.water_ahead}, wall={obs.cliff_or_wall}, clr={obs.clearance_scores})")
                            self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
                            continue
                    else:
                        progress_anchor_dist, progress_anchor_t, obstacle_streak = 999.0, now, 0

                    if frames % 4 == 1:
                        print(f"[GatherLoop] tracking {cls_name} dist={dist_px:.0f}px arrow={arrow.angle_deg:+.0f}° target={target_deg:+.0f}° err={err_deg:+.0f}°")

                    if dist_px <= 14.0:
                        if obs is not None and obs.water_ahead and ray_water_ratio(mm_crop, tx, ty) >= 0.45:
                            blocked_sectors.append((target_deg, now + blocked_sector_sec))
                            touch.stop_joystick()
                            expected_angle = wrap_180(arrow.angle_deg + touch.look_delta_deg(obs.recommended_turn_deg or 90.0))
                            continue
                        expected_angle = self.harvester.aim_close_range(
                            touch, frame, arrow, dist_px, err_deg, now, frames, stop_cb
                        )
                    else:
                        expected_angle = self.navigator.steer_cruise(
                            touch, arrow, dist_px, err_deg, self.harvester.close_aim_until, now, stop_cb
                        )

                elif (now - last_close_t) <= 2.5:
                    expected_angle = self.harvester.blind_commit_or_sweep(
                        touch, frame, arrow, expected_angle, last_close_t, now, frames
                    )
                else:
                    close_engage_start, progress_anchor_dist, progress_anchor_t, obstacle_streak = 0.0, 999.0, now, 0
                    expected_angle = self.navigator.roam_step(touch, arrow, obs, bypass_side, frames, target is not None)

                    if (now - last_target_t) >= min(6.5, no_target_sec * 0.5) and (now - last_dispersal_t) >= 7.0:
                        disp_res, expected_angle, disp_c, disp_f = self.navigator.wide_dispersal_walk(
                            ctrl, touch, frame, mm_crop, heading_now, dispersal_walk_sec,
                            hp_history, hp_critical_thres, self.combat, stop_cb,
                        )
                        last_dispersal_t = last_move_t = time.perf_counter()
                        anchor_mm = None
                        if disp_res == "STOP":
                            break
                        if disp_res == "DEAD":
                            return self._exit_node(context, argv, "PLAYER_KNOCKED_DOWN", "CheckKnownDialogs")
                        if disp_res == "COMBAT" and disp_c is not None and disp_f is not None:
                            pending_combat = (disp_c, disp_f)
                        continue

                    if (now - last_target_t) >= no_target_sec:
                        return self._exit_node(context, argv, "NO_TARGET_TIMEOUT", "CheckKnownDialogs")

                # 4) Stuck watchdog based on real minimap terrain movement
                stuck_elapsed = now - last_move_t
                if stuck_elapsed >= min(stuck_warn_sec, 2.4) and not wiggled:
                    wiggled = True
                    touch.tap_roi("jump_button", hold_ms=70)
                    touch.set_joystick(0.75, -0.65)
                    if sleep_interruptible(0.35, stop_cb):
                        break
                elif stuck_elapsed >= stuck_rescue_sec:
                    return self._exit_node(context, argv, "STUCK_OBSTACLE", "CheckKnownDialogs")

                self.session.last_loop_fps = frames / max(time.perf_counter() - t_start, 1e-3)
            if self._should_stop(context):
                return self._exit_node(context, argv, "USER_STOP", "StopGatherSafely")
        finally:
            touch.release_all()

        return CustomAction.RunResult(success=False)
