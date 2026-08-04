"""Geometry primitives shared by detection, PnP, and live pose tools."""

import math

import cv2
import numpy as np


_TAG_OBJECT_POINTS_CACHE = {}


def tag_object_points(tag_size):
    """Return AprilTag object points in TL, TR, BR, BL order."""
    key = float(tag_size)
    if key not in _TAG_OBJECT_POINTS_CACHE:
        s = key
        _TAG_OBJECT_POINTS_CACHE[key] = np.array([
            [-s / 2,  s / 2, 0],
            [ s / 2,  s / 2, 0],
            [ s / 2, -s / 2, 0],
            [-s / 2, -s / 2, 0],
        ], dtype=np.float64)
    return _TAG_OBJECT_POINTS_CACHE[key]


def dist_coeffs_array(dist_coeffs):
    """Normalize optional distortion coefficients for OpenCV calls."""
    if dist_coeffs is None:
        return None
    arr = np.array(dist_coeffs, dtype=np.float64)
    if arr.size == 0:
        return None
    return arr


def quat_normalize(q):
    q = np.array(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_align(q, reference):
    if reference is not None and float(np.dot(q, reference)) < 0:
        return -q
    return q


def quat_angle_deg(q1, q2):
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)
    dot = abs(float(np.dot(q1, q2)))
    dot = np.clip(dot, -1.0, 1.0)
    return float(np.degrees(2.0 * np.arccos(dot)))


def quat_lerp(q_prev, q_new, alpha):
    q_new = quat_align(quat_normalize(q_new), q_prev)
    return quat_normalize((1.0 - alpha) * q_prev + alpha * q_new)


def euler_to_R(yaw_deg, pitch_deg, roll_deg):
    """Convert (yaw, pitch, roll) in degrees to a 3x3 rotation matrix.

    Uses the project convention R = R_roll @ R_pitch @ R_yaw @ R_flip
    with R_flip = diag(1, -1, -1) (tag frame to camera frame flip).
    """
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    roll = np.radians(roll_deg)
    R_yaw = np.array([[np.cos(yaw), 0, -np.sin(yaw)],
                      [0, 1, 0],
                      [np.sin(yaw), 0, np.cos(yaw)]])
    R_pitch = np.array([[1, 0, 0],
                        [0, np.cos(pitch), np.sin(pitch)],
                        [0, -np.sin(pitch), np.cos(pitch)]])
    R_roll = np.array([[np.cos(roll), np.sin(roll), 0],
                       [-np.sin(roll), np.cos(roll), 0],
                       [0, 0, 1]])
    R_flip = np.diag([1, -1, -1])
    R = R_roll @ R_pitch @ R_yaw @ R_flip
    return R


def rotation_to_euler_deg(R):
    """Convert a 3x3 rotation matrix to (yaw, pitch, roll) in degrees.

    Inverse of euler_to_R: undoes the R_flip convention via R @ R_flip
    before extracting the Euler angles.
    """
    R_flip = np.diag([1, -1, -1])
    # euler_to_R: R = R_roll @ R_pitch @ R_yaw @ R_flip
    # so R @ R_flip = R_roll @ R_pitch @ R_yaw
    R_world = np.asarray(R, dtype=np.float64) @ R_flip
    sp = -R_world[2, 1]
    cp = math.sqrt(1 - min(sp * sp, 1.0))
    if cp > 1e-6:
        yaw = math.degrees(math.atan2(R_world[2, 0], R_world[2, 2]))
        pitch = math.degrees(math.asin(sp))
        roll = math.degrees(math.atan2(R_world[0, 1], R_world[1, 1]))
    else:
        pitch = math.degrees(math.copysign(math.pi / 2, sp))
        yaw = 0.0
        roll = math.degrees(math.atan2(-R_world[0, 2], R_world[0, 0]))
    return yaw, pitch, roll


def ray_plane_intersection(uv, K, rvec, tvec):
    """Ray from camera center through pixel uv, intersected with the tag plane.

    Tag plane: defined by origin = tvec (tag center in camera frame),
               normal = R[:, 2] (Z axis of tag = last column of R).

    Returns 3D point in camera frame, or None if ray is parallel to plane.
    """
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64).reshape(3, 1))
    t = np.array(tvec, dtype=np.float64).reshape(3)

    # Ray direction: K⁻¹ @ [u, v, 1]ᵀ  (in camera frame)
    K_inv = np.linalg.inv(K)
    ray_dir = K_inv @ np.array([uv[0], uv[1], 1.0], dtype=np.float64)
    ray_dir = ray_dir / np.linalg.norm(ray_dir)

    # Tag plane: normal n = R[:, 2], point on plane = t
    n = R[:, 2]
    denom = float(np.dot(ray_dir, n))

    if abs(denom) < 1e-9:
        return None  # ray parallel to plane

    # Camera center is at (0,0,0). Ray: origin + s * dir, s >= 0.
    # Plane eq: n · P = n · t
    # n · (s * dir) = n · t  =>  s = (n · t) / (n · dir)
    s = float(np.dot(t, n)) / denom
    if s <= 0:
        return None  # intersection behind camera

    return ray_dir * s

