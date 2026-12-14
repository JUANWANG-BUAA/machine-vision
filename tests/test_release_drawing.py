"""Smoke tests for release.drawing.draw_result.

Verifies that every show_axes / show_panel / show_corners combination
runs without raising on both a detected and a not-detected FrameResult,
and always returns an image of the same size.
"""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from release.drawing import draw_result
from release.schemas import FrameResult, PoseResult, TagResult

K = [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]


def make_detected_result():
    pose = PoseResult(
        ok=True,
        distance_m=0.8,
        depth_m=0.75,
        tvec=[0.05, -0.03, 0.75],
        rvec=[0.26, -0.17, 0.42],
        reprojection_error_px=0.3,
        pnp_flag="IPPE_SQUARE",
        held=False,
    )
    tag = TagResult(
        tag_id=3,
        corners=np.array(
            [[200.0, 150.0], [280.0, 150.0], [280.0, 230.0], [200.0, 230.0]]),
        center_px=np.array([240.0, 190.0]),
        bbox=(200.0, 150.0, 80.0, 80.0),
        area_px2=6400.0,
        avg_edge_px=80.0,
        roi=None,
        pose=pose,
    )
    return FrameResult(
        detected=True,
        tags=[tag],
        image_width=640,
        image_height=480,
        camera={"K": K, "dist_coeffs_used_for_pose": None},
        metadata={"tag_size_m": 0.1, "roi_source": "full"},
    )


def make_empty_result():
    return FrameResult(
        detected=False,
        tags=[],
        image_width=640,
        image_height=480,
        error="no tag",
    )


class DrawResultTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_detected_all_flag_combinations(self):
        combos = itertools.product([False, True], repeat=3)
        for show_axes, show_panel, show_corners in combos:
            with self.subTest(show_axes=show_axes, show_panel=show_panel,
                              show_corners=show_corners):
                out = draw_result(
                    self.frame, make_detected_result(),
                    show_axes=show_axes, show_panel=show_panel,
                    show_corners=show_corners)
                self.assertEqual(out.shape, self.frame.shape)
                self.assertEqual(out.dtype, self.frame.dtype)

    def test_not_detected_returns_same_size(self):
        out = draw_result(self.frame, make_empty_result())
        self.assertEqual(out.shape, self.frame.shape)

    def test_none_result_returns_same_size(self):
        out = draw_result(self.frame, None)
        self.assertEqual(out.shape, self.frame.shape)

    def test_copy_false_draws_in_place(self):
        frame = self.frame.copy()
        out = draw_result(frame, make_detected_result(), copy=False)
        self.assertIs(out, frame)
        self.assertGreater(int(np.count_nonzero(frame)), 0)

    def test_multi_tag_and_roi_overlay(self):
        from runner.common import draw_roi_overlay

        res = make_detected_result()
        tag2 = TagResult(
            tag_id=7,
            corners=np.array(
                [[360.0, 160.0], [440.0, 160.0], [440.0, 240.0], [360.0, 240.0]]),
            center_px=np.array([400.0, 200.0]),
            bbox=(360.0, 160.0, 80.0, 80.0),
            area_px2=6400.0,
            avg_edge_px=80.0,
            roi=None,
            pose=res.tags[0].pose,
        )
        res.tags.append(tag2)
        res.metadata["roi"] = (180, 130, 280, 130)
        res.metadata["dynamic_roi"] = {"next_roi": (160, 120, 320, 150)}
        out = draw_roi_overlay(self.frame, res)
        self.assertEqual(out.shape, self.frame.shape)
        self.assertGreater(int(np.count_nonzero(out)), 0)

    def test_save_distance_plot_writes_png(self):
        import tempfile
        from pathlib import Path
        from runner.plot import save_distance_plot

        rows = [
            {"true_m": 0.5, "detected": True, "distance_m": 0.496, "abs_error_mm": 4.0},
            {"true_m": 0.5, "detected": True, "distance_m": 0.502, "abs_error_mm": 2.0},
            {"true_m": 1.0, "detected": True, "distance_m": 0.994, "abs_error_mm": 6.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "distance.png"
            save_distance_plot(str(out_path), rows)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
