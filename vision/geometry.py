"""Geometry primitives shared by detection, PnP, and live pose tools."""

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


def quat_linear_blend(q_prev, q_new, alpha):
    """Linear blend (LERP) of two quaternions, then re-normalize.

    This is a fast approximation to SLERP.  For small deltas (high alpha
    values, ~0.75+) the angular error is negligible.  For large-angle
    interpolation, prefer a true SLERP implementation.
    """
    q_new = quat_align(quat_normalize(q_new), q_prev)
    return quat_normalize((1.0 - alpha) * q_prev + alpha * q_new)


# Backward-compat alias
quat_lerp = quat_linear_blend

