"""Sanity tests for geometry functions: euler roundtrip, quat roundtrip."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import numpy as np
import cv2

from vision.geometry import rotation_to_euler_deg, quat_normalize, quat_angle_deg
from vision.pnp import rvec_to_quat, quat_to_rvec, quat_to_euler_deg
from sim.simulator import euler_to_R


def test_euler_roundtrip():
    """euler_to_R → rvec → rotation_to_euler_deg should recover original angles."""
    test_cases = [
        (0, 0, 0),
        (15, 0, 0),
        (0, -10, 5),
        (-45, 0, 0),
        (-45, 15, 0),
        (30, -20, 10),
        (-30, 20, -10),
        (45, 30, -15),
    ]
    for yaw, pitch, roll in test_cases:
        R = euler_to_R(yaw, pitch, roll)
        rvec, _ = cv2.Rodrigues(R)
        yaw2, pitch2, roll2 = rotation_to_euler_deg(rvec)
        assert abs(yaw - yaw2) < 1e-6, f"yaw mismatch: {yaw} vs {yaw2}"
        assert abs(pitch - pitch2) < 1e-6, f"pitch mismatch: {pitch} vs {pitch2}"
        assert abs(roll - roll2) < 1e-6, f"roll mismatch: {roll} vs {roll2}"


def test_quat_roundtrip():
    """rvec → quat → rvec should produce the same rotation (angle-preserving)."""
    test_cases = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, -0.3, 0.0],
        [-0.8, 0.0, 0.0],
        [0.3, 0.4, -0.2],
        [1.0, -0.5, 0.7],
    ]
    for rvec_in in test_cases:
        q = rvec_to_quat(np.array(rvec_in))
        rvec_out = quat_to_rvec(q)
        R_in, _ = cv2.Rodrigues(np.array(rvec_in, dtype=np.float64).reshape(3, 1))
        R_out, _ = cv2.Rodrigues(rvec_out.reshape(3, 1))
        angle = quat_angle_deg(
            rvec_to_quat(np.array(rvec_in)),
            rvec_to_quat(rvec_out.flatten()),
        )
        assert angle < 1e-6, f"roundtrip angle error: {angle:.3e} deg"


def test_quat_normalize_zero():
    """Zero-norm quaternion should return identity."""
    q = quat_normalize([0, 0, 0, 0])
    np.testing.assert_array_almost_equal(q, [1, 0, 0, 0])


def test_quat_to_euler_zero():
    """Identity quaternion → (0, 0, 0) euler angles."""
    roll, pitch, yaw = quat_to_euler_deg([1, 0, 0, 0])
    assert abs(roll) < 1e-6
    assert abs(pitch) < 1e-6
    assert abs(yaw) < 1e-6
