"""Unit tests for vision.pnp pose solving and smoothing.

Builds synthetic corners by projecting tag_object_points with a known
pose, then checks that solve_tag_pnp recovers that pose, that
solve_pose_stable keeps its fixed RESULT_KEYS schema, that invalid PnP
flags raise ValueError, and that PoseSmoother output stays between its
two inputs.
"""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from vision.geometry import euler_to_R, quat_angle_deg, tag_object_points
from vision.pnp import (
    PoseSmoother,
    RESULT_KEYS,
    rvec_to_quat,
    solve_pose_stable,
    solve_tag_pnp,
)

TAG_SIZE = 0.1
K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
TRUE_TVEC = np.array([0.05, -0.03, 0.8])
TRUE_R = euler_to_R(15.0, -10.0, 25.0)


def synthetic_corners(rmat=TRUE_R, tvec=TRUE_TVEC):
    """Project the tag corners with a known pose into detector format (1, 4, 2)."""
    rvec, _ = cv2.Rodrigues(rmat)
    projected, _ = cv2.projectPoints(
        tag_object_points(TAG_SIZE), rvec, tvec.reshape(3, 1), K, None)
    return projected.reshape(1, 4, 2)


class SolveTagPnpTest(unittest.TestCase):
    def test_recovers_known_pose(self):
        corners = synthetic_corners()
        res = solve_tag_pnp(corners, K, TAG_SIZE, flags="IPPE_SQUARE")

        self.assertIsNone(res["error"])
        self.assertAlmostEqual(
            res["distance_m"], float(np.linalg.norm(TRUE_TVEC)), places=6)

        tvec = np.array(res["tvec"], dtype=np.float64)
        np.testing.assert_allclose(tvec, TRUE_TVEC, atol=1e-3)

        rvec = np.array(res["rvec"], dtype=np.float64).reshape(3, 1)
        R_est, _ = cv2.Rodrigues(rvec)
        # Rotation error as the angle of R_est @ R_true^T.
        R_err = R_est @ TRUE_R.T
        angle_err = math.degrees(
            math.acos(min(1.0, (np.trace(R_err) - 1.0) / 2.0)))
        self.assertLess(angle_err, 0.5)

    def test_invalid_flag_raises_value_error(self):
        corners = synthetic_corners()
        with self.assertRaises(ValueError):
            solve_tag_pnp(corners, K, TAG_SIZE, flags="NOT_A_FLAG")


class SolvePoseStableTest(unittest.TestCase):
    def test_success_without_previous_pose(self):
        corners = synthetic_corners()
        res = solve_pose_stable(corners, K, TAG_SIZE, None, previous_pose=None)

        self.assertEqual(set(res.keys()), set(RESULT_KEYS))
        self.assertIn("error", res)
        self.assertIsNone(res["error"])
        self.assertAlmostEqual(
            res["distance_m"], float(np.linalg.norm(TRUE_TVEC)), places=6)
        self.assertFalse(res["held"])
        tvec = np.array(res["tvec"], dtype=np.float64)
        np.testing.assert_allclose(tvec, TRUE_TVEC, atol=1e-3)

    def test_invalid_flag_raises_value_error(self):
        corners = synthetic_corners()
        with self.assertRaises(ValueError):
            solve_pose_stable(corners, K, TAG_SIZE, None, flag="BOGUS")


class PoseSmootherTest(unittest.TestCase):
    def test_first_update_passes_through(self):
        smoother = PoseSmoother(alpha=0.5)
        q, t = smoother.update([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(t.reshape(3), [0.0, 0.0, 1.0], atol=1e-12)

    def test_smoothed_output_lies_between_inputs(self):
        smoother = PoseSmoother(alpha=0.5)
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        smoother.update(q_identity, [0.0, 0.0, 1.0])

        rot = math.radians(20.0)
        q_new = rvec_to_quat(np.array([rot, 0.0, 0.0]))
        q_out, t_out = smoother.update(q_new, [0.0, 0.0, 3.0])

        # Translation: exactly halfway between z=1 and z=3.
        self.assertAlmostEqual(float(t_out.reshape(3)[2]), 2.0, places=9)

        # Rotation: strictly between identity (0 deg) and the 20-deg input.
        angle_from_identity = quat_angle_deg(q_out, q_identity)
        self.assertGreater(angle_from_identity, 0.0)
        self.assertLess(angle_from_identity, 20.0)

    def test_reset_clears_state(self):
        smoother = PoseSmoother(alpha=0.5)
        smoother.update([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        self.assertIsNotNone(smoother.previous_pose)
        smoother.reset()
        self.assertIsNone(smoother.previous_pose)


if __name__ == "__main__":
    unittest.main()
