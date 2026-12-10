"""Unit tests for minimap temporal tracking, terrain MAD, HP estimator, and UI-TARS parser."""

from __future__ import annotations

import json
import time
import unittest

import numpy as np

from src.brain.slow_vlm import LocalVlmClient
from src.common.config import GAME_ROI_PATH, crop_norm_roi, load_yaml
from src.common.io_utils import PROJECT_ROOT, imread_unicode
from src.vision.hud import detect_known_dialog, estimate_hp_ratio
from src.vision.minimap import detect_player_arrow, minimap_terrain_mad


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
        live_path = PROJECT_ROOT / "logs" / "live_end_screen.png"
        if live_path.exists():
            f_live = imread_unicode(live_path)
            hp = estimate_hp_ratio(f_live, rois["hp_bar"])
            self.assertIsNotNone(hp)
            assert hp is not None
            self.assertGreaterEqual(hp, 0.60)
            self.assertLessEqual(hp, 0.95)
            self.assertIsNone(detect_known_dialog(f_live))

        # Synthetic 50% green HP bar inside dark track
        canvas = np.zeros((720, 1600, 3), dtype=np.uint8)
        x1 = int(rois["hp_bar"]["x1"] * 1600)
        x2 = int(rois["hp_bar"]["x2"] * 1600)
        y1 = int(rois["hp_bar"]["y1"] * 720)
        y2 = int(rois["hp_bar"]["y2"] * 720)
        mid = (x1 + x2) // 2
        # BGR emerald green (OpenCV HSV H~75, S~180, V~200)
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
            e_win = detect_player_arrow(mm_tb, expected_angle_deg=90.0, window_deg=45.0)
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


if __name__ == "__main__":
    unittest.main()
