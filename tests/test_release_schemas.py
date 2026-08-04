"""Unit tests for release.schemas result structures.

Checks that to_dict() output is JSON serializable with the documented
key sets, and the effective_distance_m / effective_depth_m fallback
semantics (corrected=None falls back to raw, corrected=0.0 does not).
"""

from __future__ import annotations

import json
import unittest

import numpy as np

from release.schemas import FrameResult, PoseResult, TagResult

POSE_KEYS = {
    "ok", "distance_m", "depth_m", "distance_corrected_m",
    "depth_corrected_m", "tvec", "rvec", "reprojection_error_px",
    "pnp_flag", "candidates", "held", "jump_rot_deg", "jump_trans_m",
    "error",
}
TAG_KEYS = {
    "tag_id", "corners", "center_px", "bbox", "area_px2", "avg_edge_px",
    "roi", "pose",
}
FRAME_KEYS = {
    "schema_version", "timestamp", "image", "detected", "tags", "camera",
    "metadata", "error",
}


def make_pose(**kwargs):
    defaults = dict(
        ok=True,
        distance_m=0.8,
        depth_m=0.75,
        tvec=[0.1, 0.0, 0.75],
        rvec=[0.1, 0.2, 0.3],
        reprojection_error_px=0.25,
        pnp_flag="IPPE_SQUARE",
    )
    defaults.update(kwargs)
    return PoseResult(**defaults)


def make_frame(detected=True):
    tags = []
    if detected:
        tags.append(TagResult(
            tag_id=7,
            corners=np.array(
                [[100.0, 100.0], [160.0, 100.0], [160.0, 160.0], [100.0, 160.0]]),
            center_px=np.array([130.0, 130.0]),
            bbox=(100.0, 100.0, 60.0, 60.0),
            area_px2=3600.0,
            avg_edge_px=60.0,
            roi=None,
            pose=make_pose(),
        ))
    return FrameResult(
        detected=detected,
        tags=tags,
        image_width=1920,
        image_height=1080,
        timestamp=123.5,
        camera={"K": np.eye(3), "scale_x": 1.0},
        metadata={"timing_ms": {"total": 1.2}, "roi_source": "full"},
    )


class ToDictTest(unittest.TestCase):
    def test_pose_to_dict_keys_and_json(self):
        payload = make_pose().to_dict()
        self.assertEqual(set(payload.keys()), POSE_KEYS)
        json.dumps(payload)

    def test_tag_to_dict_keys_and_json(self):
        payload = make_frame().tags[0].to_dict()
        self.assertEqual(set(payload.keys()), TAG_KEYS)
        self.assertEqual(set(payload["pose"].keys()), POSE_KEYS)
        json.dumps(payload)

    def test_frame_to_dict_keys_and_json(self):
        for detected in (True, False):
            with self.subTest(detected=detected):
                payload = make_frame(detected=detected).to_dict()
                self.assertEqual(set(payload.keys()), FRAME_KEYS)
                self.assertEqual(
                    set(payload["image"].keys()), {"width", "height"})
                self.assertEqual(payload["detected"], detected)
                # numpy values inside camera/metadata must be cleaned.
                text = json.dumps(payload)
                self.assertIn('"schema_version"', text)
                self.assertEqual(
                    payload["schema_version"], "apriltag.release.result.v1")

    def test_numpy_arrays_become_lists(self):
        payload = make_frame().to_dict()
        tag = payload["tags"][0]
        self.assertIsInstance(tag["corners"], list)
        self.assertIsInstance(tag["center_px"], list)
        self.assertIsInstance(payload["camera"]["K"], list)


class EffectiveDistanceTest(unittest.TestCase):
    def test_corrected_none_falls_back_to_raw(self):
        pose = make_pose(distance_corrected_m=None, depth_corrected_m=None)
        self.assertEqual(pose.effective_distance_m, 0.8)
        self.assertEqual(pose.effective_depth_m, 0.75)

    def test_corrected_zero_does_not_fall_back(self):
        pose = make_pose(distance_corrected_m=0.0, depth_corrected_m=0.0)
        self.assertEqual(pose.effective_distance_m, 0.0)
        self.assertEqual(pose.effective_depth_m, 0.0)

    def test_corrected_value_wins(self):
        pose = make_pose(distance_corrected_m=0.82, depth_corrected_m=0.77)
        self.assertEqual(pose.effective_distance_m, 0.82)
        self.assertEqual(pose.effective_depth_m, 0.77)

    def test_missing_raw_stays_none(self):
        pose = make_pose(distance_m=None, depth_m=None)
        self.assertIsNone(pose.effective_distance_m)
        self.assertIsNone(pose.effective_depth_m)


if __name__ == "__main__":
    unittest.main()
