"""Unit tests for calib.profile.CameraProfile and calib.checkerboard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from calib.checkerboard import parse_pattern
from calib.profile import CameraProfile


def make_profile():
    return CameraProfile(
        name="unit_test_cam",
        image_width=1920,
        image_height=1080,
        K=np.array(
            [[1000.0, 0.0, 960.0], [0.0, 1010.0, 540.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=[0.1, -0.05, 0.001, 0.002, 0.0],
        reprojection_error_px=0.42,
    )


class CameraProfileRoundTripTest(unittest.TestCase):
    def test_save_load_round_trip(self):
        profile = make_profile()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "profile.json")
            profile.save(path)
            loaded = CameraProfile.load(path)

        self.assertEqual(loaded.name, profile.name)
        self.assertEqual(loaded.image_width, profile.image_width)
        self.assertEqual(loaded.image_height, profile.image_height)
        np.testing.assert_allclose(loaded.K, profile.K)
        self.assertEqual(list(loaded.dist_coeffs), profile.dist_coeffs)
        self.assertAlmostEqual(
            loaded.reprojection_error_px, profile.reprojection_error_px)

    def test_load_missing_file_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "does_not_exist.json")
            with self.assertRaises(FileNotFoundError):
                CameraProfile.load(missing)

    def test_load_invalid_json_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                CameraProfile.load(str(path))

    def test_non_matrix_k_is_coerced(self):
        profile = CameraProfile(
            name="coerced", image_width=640, image_height=480,
            K=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertIsInstance(profile.K, np.ndarray)
        with self.assertRaises(ValueError):
            CameraProfile(name="bad", image_width=640, image_height=480,
                          K=[1.0, 2.0, 3.0])


class GetScaledKTest(unittest.TestCase):
    def test_scaling(self):
        profile = make_profile()
        K_scaled = profile.get_scaled_K(960, 540)
        self.assertAlmostEqual(K_scaled[0, 0], 500.0)   # fx * 0.5
        self.assertAlmostEqual(K_scaled[1, 1], 505.0)   # fy * 0.5
        self.assertAlmostEqual(K_scaled[0, 2], 480.0)   # cx * 0.5
        self.assertAlmostEqual(K_scaled[1, 2], 270.0)   # cy * 0.5
        self.assertEqual(K_scaled[2, 2], 1.0)
        # Native resolution returns an unscaled copy.
        np.testing.assert_allclose(profile.get_scaled_K(1920, 1080), profile.K)

    def test_anisotropic_scaling(self):
        profile = make_profile()
        K_scaled = profile.get_scaled_K(960, 1080)
        self.assertAlmostEqual(K_scaled[0, 0], 500.0)
        self.assertAlmostEqual(K_scaled[1, 1], 1010.0)


class ParsePatternTest(unittest.TestCase):
    def test_valid_patterns(self):
        self.assertEqual(parse_pattern("9x6"), (9, 6))
        self.assertEqual(parse_pattern("12X9"), (12, 9))
        self.assertEqual(parse_pattern(" 7x5 "), (7, 5))

    def test_invalid_patterns_raise_value_error(self):
        for bad in ["9", "9x", "x6", "ax6", "9x6x3", "1x6", "9x1", ""]:
            with self.subTest(pattern=bad):
                with self.assertRaises(ValueError):
                    parse_pattern(bad)


if __name__ == "__main__":
    unittest.main()
