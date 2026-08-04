"""Unit tests for release.config loading and merging."""

from __future__ import annotations

import unittest
import warnings
from pathlib import Path

import numpy as np

from release.config import CONFIG_SCHEMA_VERSION, load_config, merge_dict


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "release" / "default_config.json"


class MergeDictTest(unittest.TestCase):
    def test_nested_override_keeps_untouched_keys(self):
        base = {"a": {"b": 1, "c": 2}, "d": 3}
        merged = merge_dict(base, {"a": {"b": 10}})
        self.assertEqual(merged, {"a": {"b": 10, "c": 2}, "d": 3})

    def test_inputs_are_not_mutated(self):
        base = {"a": {"b": 1}}
        updates = {"a": {"c": 2}}
        merge_dict(base, updates)
        self.assertEqual(base, {"a": {"b": 1}})
        self.assertEqual(updates, {"a": {"c": 2}})


class LoadConfigTest(unittest.TestCase):
    def test_overrides_deep_merge(self):
        config = load_config(str(CONFIG_PATH), {
            "camera": {"name": "override_cam"},
            "detection": {"dynamic_roi": {"enabled": True, "expand": 2.0}},
            "pose": {"smooth_alpha": 0.5},
        })
        # Overridden values win.
        self.assertEqual(config.camera.name, "override_cam")
        self.assertTrue(config.detection.dynamic_roi_enabled)
        self.assertEqual(config.detection.dynamic_roi_expand, 2.0)
        self.assertEqual(config.pose.smooth_alpha, 0.5)
        # Untouched fields keep the file defaults (including nested ones).
        self.assertEqual(config.camera.image_width, 1920)
        self.assertEqual(config.detection.dynamic_roi_miss_fallback, 3)
        self.assertEqual(config.detection.preprocess, "none")
        self.assertEqual(config.pose.pnp_flag, "IPPE_SQUARE")

    def test_no_overrides_matches_file(self):
        config = load_config(str(CONFIG_PATH))
        self.assertEqual(config.schema_version, CONFIG_SCHEMA_VERSION)
        self.assertEqual(config.tag.family, "DICT_APRILTAG_36h11")

    def test_invalid_tag_family_raises(self):
        config = load_config(str(CONFIG_PATH),
                             {"tag": {"family": "DICT_NOT_A_FAMILY"}})
        with self.assertRaises(ValueError):
            _ = config.tag.family_id

    def test_schema_version_mismatch_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            load_config(str(CONFIG_PATH), {"schema_version": "bogus.v0"})
        self.assertTrue(
            any("schema_version" in str(w.message) for w in caught),
            f"expected a schema_version warning, got: {[str(w.message) for w in caught]}",
        )


class ScaledKTest(unittest.TestCase):
    def test_half_resolution_halves_intrinsics(self):
        config = load_config(str(CONFIG_PATH))
        cam = config.camera
        K_scaled = cam.scaled_K(cam.image_width // 2, cam.image_height // 2)
        self.assertAlmostEqual(K_scaled[0, 0], cam.K[0, 0] / 2.0)
        self.assertAlmostEqual(K_scaled[1, 1], cam.K[1, 1] / 2.0)
        self.assertAlmostEqual(K_scaled[0, 2], cam.K[0, 2] / 2.0)
        self.assertAlmostEqual(K_scaled[1, 2], cam.K[1, 2] / 2.0)
        # Bottom-right corner and skew stay untouched.
        self.assertEqual(K_scaled[2, 2], 1.0)
        self.assertEqual(K_scaled[0, 1], 0.0)
        # The original K must not be modified in place.
        self.assertAlmostEqual(cam.K[0, 0], 1694.2494370992247)

    def test_same_resolution_returns_copy(self):
        config = load_config(str(CONFIG_PATH))
        cam = config.camera
        K_same = cam.scaled_K(cam.image_width, cam.image_height)
        np.testing.assert_allclose(K_same, cam.K)
        self.assertIsNot(K_same, cam.K)


if __name__ == "__main__":
    unittest.main()
