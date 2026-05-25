"""Release SDK behavior tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from release import AprilTagEstimator
from release.config import VisionConfig
from runner.common import merge_dict
from runner.roi_debug import make_marker_frame


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "release" / "default_config.json"


def load_test_config(overrides=None):
    with CONFIG_PATH.open(encoding="utf-8") as f:
        raw = json.load(f)
    return VisionConfig.from_dict(merge_dict(raw, overrides or {}))


class ReleaseEstimatorTest(unittest.TestCase):
    def test_detects_multiple_generated_tags(self):
        config = load_test_config({
            "tag": {"target_ids": None},
            "selection": {"max_tags": None},
            "detection": {"dynamic_roi": {"enabled": False}},
        })
        frame = make_marker_frame(config, [0, 1])

        result = AprilTagEstimator(config).process_frame(frame)
        payload = result.to_dict()

        self.assertTrue(result.detected)
        self.assertEqual({tag.tag_id for tag in result.tags}, {0, 1})
        self.assertEqual(payload["schema_version"], "apriltag.release.result.v1")
        self.assertEqual(len(payload["tags"]), 2)
        self.assertIn("timing_ms", payload["metadata"])

    def test_dynamic_roi_full_scan_recovers_roi_external_tag(self):
        config = load_test_config({
            "tag": {"target_ids": None},
            "selection": {"max_tags": None},
            "detection": {
                "dynamic_roi": {
                    "enabled": True,
                    "expand": 1.5,
                    "miss_fallback": 3,
                    "full_scan_interval": 3,
                }
            },
        })
        estimator = AprilTagEstimator(config)

        first = estimator.process_frame(make_marker_frame(config, [0]))
        second = estimator.process_frame(make_marker_frame(config, [0, 1]))
        third = estimator.process_frame(make_marker_frame(config, [0, 1]))

        self.assertEqual(first.metadata["roi_source"], "full")
        self.assertEqual({tag.tag_id for tag in first.tags}, {0})

        self.assertEqual(second.metadata["roi_source"], "dynamic")
        self.assertEqual({tag.tag_id for tag in second.tags}, {0})

        self.assertEqual(third.metadata["roi_source"], "full_scan")
        self.assertEqual({tag.tag_id for tag in third.tags}, {0, 1})
        next_roi = third.metadata["dynamic_roi"]["next_roi"]
        self.assertIsNotNone(next_roi)
        self.assertGreater(next_roi[2], 1000)


if __name__ == "__main__":
    unittest.main()
