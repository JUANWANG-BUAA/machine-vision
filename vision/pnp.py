"""PnP and reprojection helpers shared by measurement scripts."""

from typing import NamedTuple

import cv2
import numpy as np

from vision.geometry import (
    dist_coeffs_array,
    quat_align,
    quat_angle_deg,
    quat_lerp,
    quat_normalize,
    tag_object_points,
)


PNP_FLAGS = {
    "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
    "P3P": cv2.SOLVEPNP_P3P,
    "AP3P": cv2.SOLVEPNP_AP3P,
    "IPPE": cv2.SOLVEPNP_IPPE,
    "IPPE_SQUARE": cv2.SOLVEPNP_IPPE_SQUARE,
    "SQPNP": cv2.SOLVEPNP_SQPNP,
}

# Weights of the temporal jump penalty added to the reprojection error
# when scoring IPPE candidates against the previous pose.
TEMPORAL_ROT_WEIGHT = 0.20
TEMPORAL_TRANS_WEIGHT = 60.0

# Fixed key set of every solve_pose_stable result dict.
RESULT_KEYS = (
    "distance_m",
    "rvec",
    "tvec",
    "quat",
    "reproj_err",
    "candidates",
    "held",
    "jump_rot_deg",
    "jump_trans_m",
    "error",
)


class PoseCandidate(NamedTuple):
    """One filtered IPPE candidate with its selection scores."""

    jump_rejected: bool
    score: float
    err: float
    rvec: np.ndarray
    tvec: np.ndarray
    quat: np.ndarray
    count: int
    rot: float
    trans: float


def _resolve_pnp_flag(flags):
    """Map a PnP flag name to its OpenCV constant or raise ValueError."""
    if flags not in PNP_FLAGS:
        valid = ", ".join(sorted(PNP_FLAGS))
        raise ValueError(f"Unknown PnP flag {flags!r}; valid values: {valid}")
    return PNP_FLAGS[flags]


def _pose_result(**values):
    """Assemble a solve_pose_stable result dict with the fixed key set."""
    return {key: values.get(key) for key in RESULT_KEYS}


def image_points_from_corners(corners):
    return corners[0].reshape(4, 2).astype(np.float64)


def solve_tag_pnp(corners, K, tag_size, dist_coeffs=None, flags="ITERATIVE"):
    """Solve tag pose and return the project-standard measurement dict."""
    obj_points = tag_object_points(tag_size)
    img_points = image_points_from_corners(corners)
    success, rvec, tvec = cv2.solvePnP(
        obj_points, img_points, K, dist_coeffs_array(dist_coeffs),
        flags=_resolve_pnp_flag(flags))

    if not success:
        return {"distance_m": None, "rvec": None, "tvec": None,
                "error": "solvePnP failed"}
    return {
        "distance_m": float(np.linalg.norm(tvec)),
        "rvec": rvec.flatten().tolist(),
        "tvec": tvec.flatten().tolist(),
        "error": None,
    }


def project_tag_points(rvec, tvec, K, tag_size, dist_coeffs=None):
    projected, _ = cv2.projectPoints(
        tag_object_points(tag_size), rvec, tvec, K, dist_coeffs_array(dist_coeffs))
    return projected.reshape(-1, 2)


def compute_reprojection_error(corners, rvec, tvec, K, tag_size, dist_coeffs=None):
    projected = project_tag_points(rvec, tvec, K, tag_size, dist_coeffs)
    detected = corners[0].reshape(4, 2)
    error = np.linalg.norm(detected - projected, axis=1)
    return float(np.mean(error)), projected


def rvec_to_quat(rvec):
    R, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64).reshape(3, 1))
    trace = np.trace(R)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        idx = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if idx == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_to_rvec(q):
    q = quat_normalize(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    return rvec


def _collect_ippe_candidates(corners, rvecs, tvecs, K, tag_size, dc,
                             previous_pose, max_rot_jump, max_trans_jump):
    """Filter IPPE candidates (z > 0, R[2,2] < 0) and score them.

    Each candidate keeps the tag in front of the camera and facing it;
    scores combine reprojection error with a temporal jump penalty.
    Returned sorted by (jump_rejected, score), best first.
    """
    candidates = []
    for rvec, tvec in zip(rvecs, tvecs):
        if float(tvec.reshape(-1)[2]) <= 0:
            continue
        R, _ = cv2.Rodrigues(rvec)
        if float(R[2, 2]) >= 0:
            continue
        err, _ = compute_reprojection_error(
            corners, rvec, tvec, K, tag_size, dc)
        temporal = 0.0
        jump_ok = True
        q = rvec_to_quat(rvec)
        rot = 0.0
        trans = 0.0
        if previous_pose is not None:
            prev_q, prev_t = previous_pose
            q = quat_align(q, prev_q)
            rot = quat_angle_deg(q, prev_q)
            trans = float(np.linalg.norm(
                tvec.reshape(3, 1) - prev_t.reshape(3, 1)))
            jump_ok = rot <= max_rot_jump and trans <= max_trans_jump
            temporal = (TEMPORAL_ROT_WEIGHT * rot
                        + TEMPORAL_TRANS_WEIGHT * trans)
        candidates.append(PoseCandidate(
            jump_rejected=not jump_ok,
            score=err + temporal,
            err=err,
            rvec=rvec,
            tvec=tvec,
            quat=q,
            count=len(rvecs),
            rot=rot,
            trans=trans,
        ))
    candidates.sort(key=lambda c: (c.jump_rejected, c.score))
    return candidates


def solve_pose_stable(corners, K, tag_size, dist_coeffs, previous_pose=None,
                      flag="IPPE_SQUARE", max_rot_jump=45.0,
                      max_trans_jump=0.20):
    """Solve pose with IPPE candidate selection and optional temporal hold.

    Always returns a dict with the fixed RESULT_KEYS schema; values that
    do not apply (including failures) are None, and failures additionally
    carry a human-readable "error" message.
    """
    obj_points = tag_object_points(tag_size)
    img_points = image_points_from_corners(corners)
    dc = dist_coeffs_array(dist_coeffs)

    if flag == "IPPE_SQUARE":
        try:
            result = cv2.solvePnPGeneric(
                obj_points, img_points, K, dc, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            ok, rvecs, tvecs = result[0], result[1], result[2]
            if ok and len(rvecs) > 0:
                candidates = _collect_ippe_candidates(
                    corners, rvecs, tvecs, K, tag_size, dc,
                    previous_pose, max_rot_jump, max_trans_jump)
                if candidates:
                    best = candidates[0]
                    if best.jump_rejected and previous_pose is not None:
                        prev_q, prev_t = previous_pose
                        prev_r = quat_to_rvec(prev_q)
                        return _pose_result(
                            distance_m=float(np.linalg.norm(prev_t)),
                            rvec=prev_r.flatten().tolist(),
                            tvec=prev_t.flatten().tolist(),
                            quat=prev_q.tolist(),
                            reproj_err=best.err,
                            candidates=best.count,
                            held=True,
                            jump_rot_deg=best.rot,
                            jump_trans_m=best.trans,
                            error=None,
                        )
                    return _pose_result(
                        distance_m=float(np.linalg.norm(best.tvec)),
                        rvec=best.rvec.flatten().tolist(),
                        tvec=best.tvec.flatten().tolist(),
                        quat=best.quat.tolist(),
                        reproj_err=best.err,
                        candidates=best.count,
                        held=False,
                        jump_rot_deg=best.rot,
                        jump_trans_m=best.trans,
                        error=None,
                    )
        except cv2.error:
            pass

    res = solve_tag_pnp(corners, K, tag_size, dist_coeffs=dist_coeffs,
                        flags=flag)
    if res["distance_m"] is None:
        return _pose_result(error=res["error"])
    rvec = np.array(res["rvec"], dtype=np.float64).reshape(3, 1)
    tvec = np.array(res["tvec"], dtype=np.float64).reshape(3, 1)
    err, _ = compute_reprojection_error(corners, rvec, tvec, K, tag_size, dc)
    return _pose_result(
        distance_m=res["distance_m"],
        rvec=res["rvec"],
        tvec=res["tvec"],
        quat=rvec_to_quat(rvec).tolist(),
        reproj_err=err,
        candidates=1,
        held=False,
        jump_rot_deg=0.0,
        jump_trans_m=0.0,
        error=None,
    )


class PoseSmoother:
    """Exponential moving average for quaternion (SLERP) and translation."""

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.quat = None
        self.tvec = None

    def update(self, quat, tvec):
        quat = quat_normalize(np.array(quat, dtype=np.float64).reshape(4))
        tvec = np.array(tvec, dtype=np.float64).reshape(3, 1)
        if self.quat is None:
            self.quat = quat
            self.tvec = tvec
        else:
            a = self.alpha
            self.quat = quat_lerp(self.quat, quat, a)
            self.tvec = a * tvec + (1.0 - a) * self.tvec
        return self.quat.copy(), self.tvec.copy()

    def reset(self):
        self.quat = None
        self.tvec = None

    @property
    def previous_pose(self):
        if self.quat is None or self.tvec is None:
            return None
        return self.quat, self.tvec
