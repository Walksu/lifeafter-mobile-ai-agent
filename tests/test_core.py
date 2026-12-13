"""Unit tests for minimap temporal tracking, terrain MAD, HP estimator, and UI-TARS parser."""

from __future__ import annotations

import json
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.brain.dialog_triage import detect_world_map_close
from src.brain.gather_loop import GatherLoopAction, SessionState, _detect_tree_banner
from src.brain.slow_vlm import LocalVlmClient
from src.common.config import CONFIG_DIR, DEVICE_CFG_PATH, GAME_ROI_PATH, crop_norm_roi, load_yaml
from src.common.io_utils import PROJECT_ROOT, imread_unicode
from src.control.touch_harness import TouchHarness
from src.vision.combat_and_trunk import (
    CombatState,
    detect_chop_ready_axe,
    detect_combat_state,
    detect_persimmon_trunk_offset,
    detect_tree_banner,
)
from src.vision.hud import detect_known_dialog, estimate_hp_ratio
from src.vision.minimap import (
    detect_partial_persimmons,
    detect_player_arrow,
    minimap_terrain_mad,
    ray_water_ratio,
)
from src.vision.obstacle import assess_forward_obstacles


class _WaitStub:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self) -> _WaitStub:
        return self


class _FakeController:
    """Minimal controller stub for offline unit testing of TouchHarness and GatherLoopAction."""

    def __init__(self, frames: list[np.ndarray] | None = None) -> None:
        self._frames = list(frames or [])
        self._idx = 0
        self.cached_image = self._frames[0] if self._frames else np.zeros((720, 1600, 3), dtype=np.uint8)
        self.events: list[tuple[str, tuple]] = []

    def post_screencap(self) -> _WaitStub:
        if self._frames:
            self.cached_image = self._frames[min(self._idx, len(self._frames) - 1)]
            self._idx += 1
        return _WaitStub(True)

    def post_touch_down(self, x: int, y: int, contact: int = 0) -> _WaitStub:
        self.events.append(("down", (x, y, contact)))
        return _WaitStub(True)

    def post_touch_move(self, x: int, y: int, contact: int = 0) -> _WaitStub:
        self.events.append(("move", (x, y, contact)))
        return _WaitStub(True)

    def post_touch_up(self, contact: int = 0) -> _WaitStub:
        self.events.append(("up", (contact,)))
        return _WaitStub(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int, contact: int = 1) -> _WaitStub:
        self.events.append(("swipe", (x1, y1, x2, y2, duration, contact)))
        return _WaitStub(True)


def _paint_hp_bar(frame: np.ndarray, hp_roi: dict[str, float], ratio: float) -> None:
    fh, fw = frame.shape[:2]
    x1 = int(hp_roi["x1"] * fw)
    x2 = int(hp_roi["x2"] * fw)
    y1 = int(hp_roi["y1"] * fh)
    y2 = int(hp_roi["y2"] * fh)
    fill_x = x1 + int(round((x2 - x1) * max(0.0, min(1.0, ratio))))
    frame[y1:y2, x1:x2] = (20, 20, 20)
    if fill_x > x1:
        frame[y1:y2, x1:fill_x] = (120, 200, 50)


def _make_synthetic_trunk_frame(trunk_cx_norm: float) -> np.ndarray:
    frame = np.full((720, 1600, 3), (85, 130, 145), dtype=np.uint8)
    # Autumn foliage canopy overhead centered around the trunk
    cx = int(round(trunk_cx_norm * 1600))
    cv2.circle(frame, (cx, int(0.18 * 720)), 95, (25, 110, 205), -1)
    # Vertical brown bark trunk across y in [0.16, 0.50]
    cv2.rectangle(frame, (cx - 18, int(0.16 * 720)), (cx + 18, int(0.50 * 720)), (35, 58, 86), -1)
    return frame


class CoreVisionAndParserTests(unittest.TestCase):
    def test_ui_tars_native_and_json_parser(self) -> None:
        d1 = LocalVlmClient._parse_decision(
            "Thought: close popup\nAction: click(start_box='<|box_start|>(850,210)<|box_end|>')"
        )
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertEqual(d1.action, "click")
        self.assertAlmostEqual(d1.x, 0.85, places=5)
        self.assertAlmostEqual(d1.y, 0.21, places=5)

        d2 = LocalVlmClient._parse_decision(
            "Action: drag(start_box='<|box_start|>(500,600)<|box_end|>', "
            "end_box='<|box_start|>(200,600)<|box_end|>')"
        )
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertEqual(d2.action, "swipe")
        self.assertAlmostEqual(d2.x2, 0.20, places=5)

        d3 = LocalVlmClient._parse_decision("Action: press_back()")
        self.assertIsNotNone(d3)
        assert d3 is not None
        self.assertEqual(d3.action, "back")

        d4 = LocalVlmClient._parse_decision(json.dumps({"action": "click", "x": 0.75, "y": 0.3}))
        self.assertIsNotNone(d4)
        assert d4 is not None
        self.assertEqual(d4.action, "click")
        self.assertAlmostEqual(d4.x, 0.75, places=5)

    def test_hp_estimator_synthetic_and_live(self) -> None:
        rois = load_yaml(GAME_ROI_PATH)["rois"]
        probe_path = PROJECT_ROOT / "logs" / "probe_screen.png"
        if probe_path.exists():
            f_probe = imread_unicode(probe_path)
            hp = estimate_hp_ratio(f_probe, rois["hp_bar"])
            self.assertIsNotNone(hp)
            assert hp is not None
            self.assertGreaterEqual(hp, 0.50)
            self.assertLessEqual(hp, 1.00)
            self.assertIsNone(detect_known_dialog(f_probe))

        # Synthetic 50% green HP bar inside dark track
        canvas = np.zeros((720, 1600, 3), dtype=np.uint8)
        x1 = int(rois["hp_bar"]["x1"] * 1600)
        x2 = int(rois["hp_bar"]["x2"] * 1600)
        y1 = int(rois["hp_bar"]["y1"] * 720)
        y2 = int(rois["hp_bar"]["y2"] * 720)
        mid = (x1 + x2) // 2
        canvas[y1:y2, x1:mid] = (120, 200, 50)
        canvas[y1:y2, mid:x2] = (20, 20, 20)
        syn_hp = estimate_hp_ratio(canvas, rois["hp_bar"])
        self.assertIsNotNone(syn_hp)
        assert syn_hp is not None
        self.assertAlmostEqual(syn_hp, 0.50, delta=0.05)

    def test_temporal_arrow_and_terrain_mad(self) -> None:
        rois = load_yaml(GAME_ROI_PATH)["rois"]
        tb = PROJECT_ROOT / "logs" / "touch_before.png"
        t1 = PROJECT_ROOT / "logs" / "turn_dbg_1.png"
        t2 = PROJECT_ROOT / "logs" / "turn_dbg_2.png"
        if not (tb.exists() and t1.exists() and t2.exists()):
            self.skipTest("Sample screenshots not present in logs/")

        mm_tb, _ = crop_norm_roi(imread_unicode(tb), rois["minimap"])
        t0 = time.perf_counter()
        for _ in range(30):
            e_full = detect_player_arrow(mm_tb)
        ms_full = (time.perf_counter() - t0) * 1000 / 30

        t0 = time.perf_counter()
        for _ in range(30):
            e_win = detect_player_arrow(mm_tb, expected_angle_deg=-135.0, window_deg=45.0)
        ms_win = (time.perf_counter() - t0) * 1000 / 30

        self.assertIsNotNone(e_full)
        self.assertIsNotNone(e_win)
        assert e_full is not None and e_win is not None
        self.assertEqual(e_full.angle_deg, e_win.angle_deg)
        self.assertLess(ms_win, ms_full)
        print(f"\n[perf] arrow full={ms_full:.2f}ms vs window={ms_win:.2f}ms")

        mm1, _ = crop_norm_roi(imread_unicode(t1), rois["minimap"])
        mm2, _ = crop_norm_roi(imread_unicode(t2), rois["minimap"])
        turn_mad = minimap_terrain_mad(mm1, mm2)
        self.assertLess(turn_mad, 1.5)
        print(f"[perf] pure-turn minimap ring MAD={turn_mad:.2f}")

    def test_water_ray_and_persimmon_level_only(self) -> None:
        # Synthetic minimap: left half dark teal river, right half warm green-brown land
        mm_syn = np.zeros((160, 160, 3), dtype=np.uint8)
        mm_syn[:, :80] = (80, 75, 50)    # BGR dark teal river: min(B,G)-R = 25 >= 4, R=50 < 92
        mm_syn[:, 80:] = (90, 120, 130)  # BGR warm land
        self.assertGreater(ray_water_ratio(mm_syn, 20.0, 80.0), 0.8)
        self.assertAlmostEqual(ray_water_ratio(mm_syn, 140.0, 80.0), 0.0, places=5)

        iz_dirs = sorted((PROJECT_ROOT / "datasets" / "interact").glob("gather_real_*"))
        if iz_dirs:
            iz_556 = imread_unicode(iz_dirs[-1] / "iz_00556.png")
            iz_880 = imread_unicode(iz_dirs[-1] / "iz_00880.png")
            iz_250 = imread_unicode(iz_dirs[-1] / "iz_00250.png")
            self.assertTrue(_detect_tree_banner(iz_556, persimmon_only=True))
            self.assertTrue(_detect_tree_banner(iz_880, persimmon_only=True))
            self.assertFalse(_detect_tree_banner(iz_250, persimmon_only=True))

    def test_occluded_arrow_rejected_by_min_confidence(self) -> None:
        # Synthetic occluded minimap center (no bright sharp white arrow) should return None
        mm_noise = np.full((160, 160, 3), 120, dtype=np.uint8)
        mm_noise[68:92, 68:92] = (230, 230, 230)  # Large white block mimicking craft bench icon
        self.assertIsNone(detect_player_arrow(mm_noise))

        chk_mm = PROJECT_ROOT / "logs" / "check_now_mm.png"
        if chk_mm.exists():
            self.assertIsNone(detect_player_arrow(imread_unicode(chk_mm)))

    def test_partial_persimmon_detection(self) -> None:
        ds = PROJECT_ROOT / "datasets" / "minimap" / "gather_real_20261210_201836"
        if not ds.exists():
            self.skipTest("Minimap dataset not present")
        # 01003 has a persimmon half-occluded by player arrow
        hits_1003 = detect_partial_persimmons(imread_unicode(ds / "mm_01003.png"))
        self.assertGreaterEqual(len(hits_1003), 1)
        # 00144 has two persimmons (one near dark icon)
        hits_0144 = detect_partial_persimmons(imread_unicode(ds / "mm_00144.png"))
        self.assertEqual(len(hits_0144), 2)
        # 00855 & 01052 have no persimmons (only grass / green camp house icon)
        self.assertEqual(detect_partial_persimmons(imread_unicode(ds / "mm_00855.png")), [])
        self.assertEqual(detect_partial_persimmons(imread_unicode(ds / "mm_01052.png")), [])

        zoom4 = PROJECT_ROOT / "logs" / "live_end_mm_zoom4.png"
        if zoom4.exists():
            import cv2

            mm_z4 = cv2.resize(imread_unicode(zoom4), (160, 168), interpolation=cv2.INTER_AREA)
            hits_z4 = detect_partial_persimmons(mm_z4)
            self.assertGreaterEqual(len(hits_z4), 1)

    def test_detect_tree_banner_tight_templates(self) -> None:
        iz_dirs = sorted((PROJECT_ROOT / "datasets" / "interact").glob("gather_real_*"))
        if not iz_dirs:
            self.skipTest("Interact dataset not present")
        ds = iz_dirs[-1]
        for fname in ("iz_00031.png", "iz_00109.png", "iz_00556.png", "iz_00880.png"):
            img = imread_unicode(ds / fname)
            self.assertTrue(detect_tree_banner(img, persimmon_only=True), msg=f"Failed {fname}")
            self.assertTrue(detect_tree_banner(img, persimmon_only=False), msg=f"Failed lvl {fname}")
            dimmed = np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
            self.assertTrue(detect_tree_banner(dimmed, persimmon_only=True), msg=f"Failed dimmed {fname}")

        iz_250 = imread_unicode(ds / "iz_00250.png")
        self.assertFalse(detect_tree_banner(iz_250, persimmon_only=True))
        dark_neg = np.full((158, 336, 3), 12, dtype=np.uint8)
        self.assertFalse(detect_tree_banner(dark_neg, persimmon_only=False))
        self.assertFalse(detect_tree_banner(dark_neg, persimmon_only=True))

        # Verify axe-highlight gate distinguishes ready-to-chop frames from too-far banner frames
        canvas_pos = np.zeros((720, 1600, 3), dtype=np.uint8)
        canvas_pos[int(0.36 * 720) : int(0.36 * 720) + 159, int(0.715 * 1600) : int(0.715 * 1600) + 272] = imread_unicode(ds / "iz_00032.png")
        self.assertTrue(detect_chop_ready_axe(canvas_pos))
        canvas_neg = np.zeros((720, 1600, 3), dtype=np.uint8)
        canvas_neg[int(0.36 * 720) : int(0.36 * 720) + 159, int(0.715 * 1600) : int(0.715 * 1600) + 272] = imread_unicode(ds / "iz_00031.png")
        self.assertFalse(detect_chop_ready_axe(canvas_neg))
        with patch("src.vision.combat_and_trunk._load_gray_template", return_value=None):
            self.assertFalse(detect_chop_ready_axe(canvas_pos))

    def test_detect_persimmon_trunk_offset(self) -> None:
        left_dx = detect_persimmon_trunk_offset(_make_synthetic_trunk_frame(0.35))
        center_dx = detect_persimmon_trunk_offset(_make_synthetic_trunk_frame(0.50))
        right_dx = detect_persimmon_trunk_offset(_make_synthetic_trunk_frame(0.65))
        self.assertIsNotNone(left_dx)
        self.assertIsNotNone(center_dx)
        self.assertIsNotNone(right_dx)
        assert left_dx is not None and center_dx is not None and right_dx is not None
        self.assertLess(left_dx, -0.15)
        self.assertLess(abs(center_dx), 0.12)
        self.assertGreater(right_dx, 0.15)
        self.assertIsNone(detect_persimmon_trunk_offset(np.full((720, 1600, 3), 100, dtype=np.uint8)))

        chk = PROJECT_ROOT / "logs" / "check_before_live.png"
        tb = PROJECT_ROOT / "logs" / "touch_before.png"
        t2 = PROJECT_ROOT / "logs" / "turn_dbg_2.png"
        water_img = PROJECT_ROOT / "logs" / "joy_dbg_0.png"
        if chk.exists() and tb.exists() and t2.exists() and water_img.exists():
            d_chk = detect_persimmon_trunk_offset(imread_unicode(chk))
            d_tb = detect_persimmon_trunk_offset(imread_unicode(tb))
            d_t2 = detect_persimmon_trunk_offset(imread_unicode(t2))
            self.assertIsNotNone(d_chk)
            self.assertIsNotNone(d_tb)
            self.assertIsNotNone(d_t2)
            assert d_chk is not None and d_tb is not None and d_t2 is not None
            self.assertLess(abs(d_chk), 0.15)
            self.assertLess(d_tb, -0.20)
            self.assertGreater(d_t2, 0.15)
            self.assertIsNone(detect_persimmon_trunk_offset(imread_unicode(water_img)))

    def test_assess_forward_obstacles_real_synthetic_and_latency(self) -> None:
        rois = load_yaml(GAME_ROI_PATH)["rois"]
        # Synthetic climbable rock ledge: open sky/walkable upper, grey rock band at bottom
        ledge = np.full((720, 1600, 3), (45, 115, 160), dtype=np.uint8)
        ledge[: int(0.34 * 720), :] = (185, 175, 160)
        ledge[int(0.52 * 720) :, :] = (110, 112, 115)
        ledge_obs = assess_forward_obstacles(ledge, None, None)
        self.assertTrue(ledge_obs.should_jump)
        self.assertTrue(ledge_obs.center_blocked)

        # Server announcement banner across y in [0.22..0.28] must be masked out (ay1 < ay2)
        open_walk = np.full((720, 1600, 3), (45, 115, 160), dtype=np.uint8)
        open_walk[: int(0.34 * 720), :] = (185, 175, 160)
        open_walk[int(0.22 * 720) : int(0.28 * 720), :] = (25, 25, 25)
        banner_obs = assess_forward_obstacles(open_walk, None, None)
        self.assertFalse(banner_obs.cliff_or_wall)

        # Synthetic parked yellow SUV blocking center
        suv = np.full((720, 1600, 3), (45, 115, 160), dtype=np.uint8)
        suv[int(0.28 * 720) : int(0.45 * 720), int(0.40 * 1600) : int(0.60 * 1600)] = (20, 22, 24)
        suv[int(0.45 * 720) : int(0.68 * 720), int(0.40 * 1600) : int(0.60 * 1600)] = (35, 195, 225)
        suv_obs = assess_forward_obstacles(suv, None, None)
        self.assertTrue(suv_obs.cliff_or_wall)
        self.assertTrue(suv_obs.center_blocked)

        water_p = PROJECT_ROOT / "logs" / "joy_dbg_0.png"
        probe_p = PROJECT_ROOT / "logs" / "probe_screen.png"
        ta_p = PROJECT_ROOT / "logs" / "touch_after.png"
        cb_p = PROJECT_ROOT / "logs" / "check_before_live.png"
        if water_p.exists() and probe_p.exists() and ta_p.exists() and cb_p.exists():
            f_water = imread_unicode(water_p)
            mm_water, _ = crop_norm_roi(f_water, rois["minimap"])
            arr_water = detect_player_arrow(mm_water)
            o_water = assess_forward_obstacles(f_water, mm_water, arr_water.angle_deg if arr_water else None)
            self.assertTrue(o_water.water_ahead)
            self.assertTrue(o_water.center_blocked)

            f_probe = imread_unicode(probe_p)
            mm_probe, _ = crop_norm_roi(f_probe, rois["minimap"])
            arr_probe = detect_player_arrow(mm_probe)
            o_probe = assess_forward_obstacles(f_probe, mm_probe, arr_probe.angle_deg if arr_probe else None)
            self.assertTrue(o_probe.cliff_or_wall)
            self.assertTrue(o_probe.center_blocked)

            f_ta = imread_unicode(ta_p)
            mm_ta, _ = crop_norm_roi(f_ta, rois["minimap"])
            arr_ta = detect_player_arrow(mm_ta)
            o_ta = assess_forward_obstacles(f_ta, mm_ta, arr_ta.angle_deg if arr_ta else None)
            self.assertTrue(o_ta.cliff_or_wall)
            self.assertTrue(o_ta.center_blocked)

            f_cb = imread_unicode(cb_p)
            mm_cb, _ = crop_norm_roi(f_cb, rois["minimap"])
            arr_cb = detect_player_arrow(mm_cb)
            o_cb = assess_forward_obstacles(f_cb, mm_cb, arr_cb.angle_deg if arr_cb else None)
            self.assertFalse(o_cb.center_blocked)

            # Latency check (<5ms per frame warm on CPU)
            assess_forward_obstacles(f_water, mm_water, arr_water.angle_deg if arr_water else None)
            t0 = time.perf_counter()
            for _ in range(50):
                assess_forward_obstacles(f_water, mm_water, arr_water.angle_deg if arr_water else None)
            ms_obs = (time.perf_counter() - t0) * 1000.0 / 50.0
            self.assertLess(ms_obs, 5.0)
            print(f"\n[perf] assess_forward_obstacles={ms_obs:.2f}ms/frame")

    def test_detect_combat_state_and_weapon_and_vignette(self) -> None:
        roi_cfg = load_yaml(GAME_ROI_PATH)
        hp_roi = roi_cfg["rois"]["hp_bar"]

        # Safe frame -> NONE
        safe_f = np.full((720, 1600, 3), (95, 110, 100), dtype=np.uint8)
        _paint_hp_bar(safe_f, hp_roi, 0.95)
        hist: deque[tuple[float, float]] = deque()
        st_safe = detect_combat_state(safe_f, None, roi_cfg, hist, now=1.0)
        self.assertEqual(st_safe.status, "NONE")

        # Sharp HP drop requires 2 consecutive low readings (1-frame dip stays NONE)
        drop_f = safe_f.copy()
        _paint_hp_bar(drop_f, hp_roi, 0.72)
        st_dip = detect_combat_state(drop_f, None, roi_cfg, hist, now=1.2)
        self.assertEqual(st_dip.status, "NONE")
        st_drop = detect_combat_state(drop_f, None, roi_cfg, hist, now=1.5)
        self.assertEqual(st_drop.status, "UNDER_ATTACK")
        self.assertIn("hp_drop", st_drop.reason)

        # Left red damage vignette -> UNDER_ATTACK with negative dx
        vig_f = np.full((720, 1600, 3), (95, 110, 100), dtype=np.uint8)
        _paint_hp_bar(vig_f, hp_roi, 0.95)
        vig_f[int(0.20 * 720) : int(0.80 * 720), : int(0.05 * 1600)] = (20, 20, 220)
        st_vig = detect_combat_state(vig_f, None, roi_cfg, deque(), now=2.0)
        self.assertEqual(st_vig.status, "UNDER_ATTACK")
        self.assertIsNotNone(st_vig.target_dx_norm)
        assert st_vig.target_dx_norm is not None
        self.assertLess(st_vig.target_dx_norm, -0.5)

        # Synthetic orange-brown bottom dirt must NOT false-trigger red_vignette
        dirt_f = safe_f.copy()
        dirt_f[int(0.92 * 720) :, :] = (40, 95, 165)
        self.assertEqual(detect_combat_state(dirt_f, None, roi_cfg, deque(), now=2.5).status, "NONE")

        # HP zero -> DEAD
        dead_f = safe_f.copy()
        _paint_hp_bar(dead_f, hp_roi, 0.0)
        st_dead = detect_combat_state(dead_f, None, roi_cfg, deque(), now=3.0)
        self.assertEqual(st_dead.status, "DEAD")

        # Live frame check + minimap close danger_monster
        probe_p = PROJECT_ROOT / "logs" / "probe_screen.png"
        if probe_p.exists():
            f_probe = imread_unicode(probe_p)
            st_live = detect_combat_state(f_probe, None, roi_cfg, deque(), now=4.0)
            self.assertEqual(st_live.status, "NONE")
            self.assertEqual(st_live.prefer_weapon, "knife")

        ds_mm = PROJECT_ROOT / "datasets" / "minimap" / "gather_real_20261210_201836" / "mm_00249.png"
        if ds_mm.exists():
            mm_mon = imread_unicode(ds_mm)
            st_mm = detect_combat_state(safe_f, mm_mon, roi_cfg, deque(), now=5.0)
            self.assertEqual(st_mm.status, "UNDER_ATTACK")
            self.assertIsNotNone(st_mm.monster_in_mm)
            self.assertIn("close_danger_monster", st_mm.reason)

    def test_fine_ibvs_aiming_and_world_map_close(self) -> None:
        roi_cfg = load_yaml(GAME_ROI_PATH)
        dev_cfg = load_yaml(DEVICE_CFG_PATH)
        ctrl = _FakeController()
        touch = TouchHarness(ctrl, roi_cfg, dev_cfg)  # type: ignore[arg-type]

        # Coarse deadzone (14 deg) ignores 8 deg; fine mode (~4 deg deadzone) turns
        self.assertEqual(touch.look_delta_deg(8.0, fine=False), 0.0)
        self.assertEqual(len(ctrl.events), 0)
        turned = touch.fine_look_delta_deg(8.0)
        self.assertGreater(turned, 0.0)
        self.assertGreater(len(ctrl.events), 0)

        ctrl.events.clear()
        aim_deg = touch.aim_screen_dx(-0.35)
        self.assertLess(aim_deg, 0.0)
        self.assertGreater(len(ctrl.events), 0)

        map_p = PROJECT_ROOT / "logs" / "check_opt2_pos.png"
        probe_p = PROJECT_ROOT / "logs" / "probe_screen.png"
        if map_p.exists() and probe_p.exists():
            hit = detect_world_map_close(imread_unicode(map_p), roi_cfg)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertAlmostEqual(hit[0], 0.916, delta=0.02)
            self.assertAlmostEqual(hit[1], 0.068, delta=0.02)
            self.assertIsNone(detect_world_map_close(imread_unicode(probe_p), roi_cfg))

    def test_combat_loop_branching_and_blocked_sectors(self) -> None:
        roi_cfg = load_yaml(GAME_ROI_PATH)
        dev_cfg = load_yaml(DEVICE_CFG_PATH)
        agent_cfg = load_yaml(CONFIG_DIR / "agent.yaml")
        agent_cfg["combat"]["combat_burst_taps"] = 1
        agent_cfg["combat"]["flee_duration_sec"] = 0.05
        hp_roi = roi_cfg["rois"]["hp_bar"]

        session = SessionState()
        action = GatherLoopAction(roi_cfg, dev_cfg, agent_cfg, session)

        # Threat classification helper
        self.assertTrue(action._is_active_threat(CombatState(status="DEAD"), 0.25))
        self.assertTrue(action._is_active_threat(CombatState(status="NONE", hp_ratio=0.20), 0.25))
        self.assertTrue(action._is_active_threat(CombatState(status="UNDER_ATTACK", reason="hp_drop"), 0.25))
        self.assertFalse(action._is_active_threat(CombatState(status="NONE", hp_ratio=0.90), 0.25))

        # 1) Critical HP (<25%) -> immediate flee
        with patch("src.brain.gather_loop.imwrite_unicode"):
            low_f = np.full((720, 1600, 3), (95, 110, 100), dtype=np.uint8)
            _paint_hp_bar(low_f, hp_roi, 0.18)
            ctrl_flee = _FakeController([low_f])
            ctx_flee = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=ctrl_flee))
            touch_flee = TouchHarness(ctrl_flee, roi_cfg, dev_cfg)  # type: ignore[arg-type]
            res_flee, _ = action._handle_combat(
                ctx_flee,  # type: ignore[arg-type]
                ctrl_flee,
                touch_flee,
                low_f,
                CombatState(status="UNDER_ATTACK", prefer_weapon="fist", hp_ratio=0.18, reason="hp_low"),
                deque(),
                0.0,
            )
            self.assertEqual(res_flee, "FLED")
            self.assertEqual(session.flee_events, 1)

            # 2) Combat engagement that clears threat -> CLEARED + combat_kills incremented only when monster/HP drop seen
            safe_f = np.full((720, 1600, 3), (95, 110, 100), dtype=np.uint8)
            _paint_hp_bar(safe_f, hp_roi, 0.90)
            ctrl_clear = _FakeController([safe_f] * 12)
            ctx_clear = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=ctrl_clear))
            touch_clear = TouchHarness(ctrl_clear, roi_cfg, dev_cfg)  # type: ignore[arg-type]
            res_vig, _ = action._handle_combat(
                ctx_clear,  # type: ignore[arg-type]
                ctrl_clear,
                touch_clear,
                safe_f,
                CombatState(status="UNDER_ATTACK", target_dx_norm=0.25, prefer_weapon="knife", hp_ratio=0.90, reason="red_vignette"),
                deque(),
                0.0,
            )
            self.assertEqual(res_vig, "CLEARED")
            self.assertEqual(session.combat_kills, 0)

            ctrl_kill = _FakeController([safe_f] * 12)
            ctx_kill = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=ctrl_kill))
            touch_kill = TouchHarness(ctrl_kill, roi_cfg, dev_cfg)  # type: ignore[arg-type]
            res_clear, _ = action._handle_combat(
                ctx_kill,  # type: ignore[arg-type]
                ctrl_kill,
                touch_kill,
                safe_f,
                CombatState(
                    status="UNDER_ATTACK",
                    target_dx_norm=0.25,
                    prefer_weapon="gun",
                    monster_in_mm=(90.0, 70.0),
                    hp_ratio=0.90,
                    reason="close_danger_monster",
                ),
                deque(),
                0.0,
            )
            self.assertEqual(res_clear, "CLEARED")
            self.assertEqual(session.combat_kills, 1)

        # 3) Blocked-sector filtering skips blocked North bearing and returns None when all blocked
        mm_two = np.full((160, 160, 3), (80, 110, 120), dtype=np.uint8)
        # Bright green plant blob at North (80, 35) and East (125, 80)
        cv2.circle(mm_two, (80, 35), 4, (40, 230, 110), -1)
        cv2.circle(mm_two, (125, 80), 4, (40, 230, 110), -1)
        picked = action._find_nearest_target(mm_two, blocked_bearings=[0.0])
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertGreater(picked[0], 100.0)
        self.assertIsNone(action._find_nearest_target(mm_two, blocked_bearings=[0.0, 90.0]))


if __name__ == "__main__":
    unittest.main()
