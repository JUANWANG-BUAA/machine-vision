"""Unit tests for vision.geometry primitives.

Covers the TL/TR/BR/BL corner-order contract of tag_object_points (shared
by sim/, vision/detector.py and vision/pnp.py), the euler_to_R /
rotation_to_euler_deg round trip including the R_flip convention, basic
quaternion helper properties, and ray_plane_intersection edge cases.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from vision.geometry import (
    euler_to_R,
    quat_align,
    quat_angle_deg,
    quat_lerp,
    quat_normalize,
    ray_plane_intersection,
    rotation_to_euler_deg,
    tag_object_points,
)


class TagObjectPointsTest(unittest.TestCase):
    def test_shape_dtype_and_planarity(self):
        obj = tag_object_points(0.1)
        self.assertEqual(obj.shape, (4, 3))
        self.assertEqual(obj.dtype, np.float64)
        self.assertTrue(np.allclose(obj[:, 2], 0.0))

    def test_tl_tr_br_bl_order(self):
        s = 0.16
        tl, tr, br, bl = tag_object_points(s)
        np.testing.assert_allclose(tl, [-s / 2, s / 2, 0])
        np.testing.assert_allclose(tr, [s / 2, s / 2, 0])
        np.testing.assert_allclose(br, [s / 2, -s / 2, 0])
        np.testing.assert_allclose(bl, [-s / 2, -s / 2, 0])
        # Semantic contract: TL has (-x, +y), TR (+x, +y), BR (+x, -y), BL (-x, -y).
        self.assertLess(tl[0], 0)
        self.assertGreater(tl[1], 0)
        self.assertGreater(tr[0], 0)
        self.assertGreater(tr[1], 0)
        self.assertGreater(br[0], 0)
        self.assertLess(br[1], 0)
        self.assertLess(bl[0], 0)
        self.assertLess(bl[1], 0)

    def test_size_scales_points(self):
        obj = tag_object_points(0.2)
        self.assertAlmostEqual(float(np.linalg.norm(obj[0] - obj[1])), 0.2)


class EulerRoundTripTest(unittest.TestCase):
    def test_zero_angles_give_r_flip(self):
        # With no rotation the convention reduces to the tag->camera flip.
        np.testing.assert_allclose(
            euler_to_R(0.0, 0.0, 0.0), np.diag([1.0, -1.0, -1.0]), atol=1e-12)

    def test_result_is_proper_rotation(self):
        R = euler_to_R(30.0, 20.0, 10.0)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=9)

    def test_round_trip(self):
        for yaw, pitch, roll in [
            (0.0, 0.0, 0.0),
            (30.0, 20.0, 10.0),
            (-45.0, 15.0, 60.0),
            (120.0, -30.0, -80.0),
        ]:
            with self.subTest(yaw=yaw, pitch=pitch, roll=roll):
                R = euler_to_R(yaw, pitch, roll)
                y2, p2, r2 = rotation_to_euler_deg(R)
                self.assertAlmostEqual(y2, yaw, places=6)
                self.assertAlmostEqual(p2, pitch, places=6)
                self.assertAlmostEqual(r2, roll, places=6)


class QuaternionTest(unittest.TestCase):
    def test_normalize_unit_and_fallback(self):
        np.testing.assert_allclose(
            quat_normalize([2.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])
        # Degenerate input falls back to the identity quaternion.
        np.testing.assert_allclose(
            quat_normalize([0.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])
        q = quat_normalize([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)

    def test_align_flips_opposite_hemisphere(self):
        q = np.array([-1.0, 0.0, 0.0, 0.0])
        ref = np.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(quat_align(q, ref), ref)
        # Same-hemisphere input is returned unchanged.
        same = np.array([0.9, 0.1, 0.0, 0.0])
        np.testing.assert_allclose(quat_align(same, ref), same)
        # None reference disables alignment.
        np.testing.assert_allclose(quat_align(q, None), q)

    def test_lerp_endpoints_and_midpoint(self):
        q_prev = np.array([1.0, 0.0, 0.0, 0.0])
        q_new = np.array([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(quat_lerp(q_prev, q_new, 0.0), q_prev, atol=1e-12)
        np.testing.assert_allclose(quat_lerp(q_prev, q_new, 1.0), q_new, atol=1e-12)
        mid = quat_lerp(q_prev, q_new, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 1.0, places=12)
        # Midpoint of a 180-degree separation sits at 90 degrees from both.
        self.assertAlmostEqual(quat_angle_deg(mid, q_prev), 90.0, places=6)
        self.assertAlmostEqual(quat_angle_deg(mid, q_new), 90.0, places=6)


class RayPlaneIntersectionTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])

    def test_hits_tag_plane(self):
        # Tag plane at tvec, normal +Z (identity rotation); center pixel ray.
        tvec = [0.1, 0.2, 0.5]
        hit = ray_plane_intersection((320.0, 240.0), self.K, [0.0, 0.0, 0.0], tvec)
        self.assertIsNotNone(hit)
        np.testing.assert_allclose(hit, [0.0, 0.0, 0.5], atol=1e-9)

    def test_parallel_ray_returns_none(self):
        # Rotate 90 deg about X so the plane normal points along -Y;
        # a ray with zero Y direction is then parallel to the plane.
        K = np.eye(3)
        rvec = [math.pi / 2.0, 0.0, 0.0]
        hit = ray_plane_intersection((10.0, 0.0), K, rvec, [0.0, 0.0, 1.0])
        self.assertIsNone(hit)

    def test_intersection_behind_camera_returns_none(self):
        # Tag plane behind the camera (negative z) yields s <= 0.
        hit = ray_plane_intersection(
            (320.0, 240.0), self.K, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0])
        self.assertIsNone(hit)


if __name__ == "__main__":
    unittest.main()
