"""Unit tests for minimap temporal tracking, terrain MAD, HP estimator, and UI-TARS parser."""

from __future__ import annotations

import json
import time
import unittest

import numpy as np

from src.brain.gather_loop import _detect_tree_banner
from src.brain.slow_vlm import LocalVlmClient
from src.common.config import GAME_ROI_PATH, crop_norm_roi, load_yaml
from src.common.io_utils import PROJECT_ROOT, imread_unicode
from src.vision.hud import detect_known_dialog, estimate_hp_ratio
from src.vision.minimap import (
    detect_partial_persimmons,
    detect_player_arrow,
    minimap_terrain_mad,
    ray_water_ratio,
)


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


if __name__ == "__main__":
    unittest.main()
