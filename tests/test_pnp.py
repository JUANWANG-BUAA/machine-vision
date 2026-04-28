"""Sanity tests for PnP with perfect synthetic corners."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import cv2

from vision.pnp import solve_tag_pnp, solve_pose_homography, solve_pose_stable
from vision.geometry import tag_object_points, dist_coeffs_array

# Synthetic camera: 1920x1080, fx=fy=1600, cx=960, cy=540
K = np.array([
    [1600, 0, 960],
    [0, 1600, 540],
    [0, 0, 1],
], dtype=np.float64)

TAG_SIZE = 0.1  # 10cm tag


def _project_perfect_corners(rvec, tvec):
    """Project tag corners with given pose, return in ArUco format."""
    obj = tag_object_points(TAG_SIZE)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return [proj.astype(np.float32)]


def test_pnp_perfect_frontal():
    """Perfect frontal tag at 1m — PnP should recover exact pose."""
    tvec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rvec = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    corners = _project_perfect_corners(rvec, tvec)

    res = solve_tag_pnp(corners, K, TAG_SIZE, flags="ITERATIVE")
    assert res["distance_m"] is not None
    assert abs(res["distance_m"] - 1.0) < 1e-6, f"distance: {res['distance_m']}"


def test_homography_perfect_frontal():
    """Homography on perfect frontal tag should recover exact pose."""
    tvec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rvec = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    corners = _project_perfect_corners(rvec, tvec)

    res = solve_pose_homography(corners, K, TAG_SIZE)
    assert res["distance_m"] is not None
    assert abs(res["distance_m"] - 1.0) < 1e-4, f"distance: {res['distance_m']}"


def test_pnp_perfect_angled():
    """Tag at 45° yaw, 1.414m away — distance should be correct."""
    tvec = np.array([1.0, 0.0, 1.0], dtype=np.float64)  # ||t|| = sqrt(2) ≈ 1.414
    R, _ = cv2.Rodrigues(np.array([0.0, -0.785398, 0.0], dtype=np.float64))  # -45° around Y
    tvec_cam = R @ tvec
    rvec, _ = cv2.Rodrigues(R)
    corners = _project_perfect_corners(rvec, tvec_cam)

    expected_dist = float(np.linalg.norm(tvec_cam))
    res = solve_tag_pnp(corners, K, TAG_SIZE, flags="ITERATIVE")
    assert res["distance_m"] is not None
    assert abs(res["distance_m"] - expected_dist) < 1e-4


def test_stable_rejects_mirror_solution():
    """solve_pose_stable with IPPE_SQUARE should not return a behind-camera pose."""
    tvec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rvec = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    corners = _project_perfect_corners(rvec, tvec)

    res = solve_pose_stable(corners, K, TAG_SIZE, dist_coeffs=None,
                            flag="IPPE_SQUARE")
    assert res["distance_m"] is not None
    assert res["distance_m"] > 0
    # Should NOT be held (first frame, no previous pose)
    assert res.get("held", False) is False


def test_homography_with_distortion():
    """Homography with zero distortion should match non-distorted result."""
    tvec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rvec = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    corners = _project_perfect_corners(rvec, tvec)

    res_no_dist = solve_pose_homography(corners, K, TAG_SIZE, dist_coeffs=None)
    res_zero_dist = solve_pose_homography(corners, K, TAG_SIZE, dist_coeffs=[0, 0, 0, 0, 0])
    assert res_no_dist["distance_m"] is not None
    assert res_zero_dist["distance_m"] is not None
    # Zero distortion should give nearly identical results
    assert abs(res_no_dist["distance_m"] - res_zero_dist["distance_m"]) < 1e-6
