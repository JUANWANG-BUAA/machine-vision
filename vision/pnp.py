"""PnP and reprojection helpers shared by measurement scripts."""

import cv2
import numpy as np

from vision.geometry import (
    dist_coeffs_array,
    quat_align,
    quat_angle_deg,
    quat_linear_blend,
    quat_normalize,
    tag_object_points,
)

# Temporal hold penalty weights for solve_pose_stable()
# Empirically tuned for 1080p@30fps on RPi4
TEMPORAL_ROT_WEIGHT = 0.20   # degrees → penalty contribution
TEMPORAL_TRANS_WEIGHT = 60.0  # meters → penalty contribution
# Recovery: force-accept best candidate after N consecutive rejections
MAX_CONSECUTIVE_HOLD = 5


PNP_FLAGS = {
    "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
    "P3P": cv2.SOLVEPNP_P3P,
    "AP3P": cv2.SOLVEPNP_AP3P,
    "IPPE": cv2.SOLVEPNP_IPPE,
    "IPPE_SQUARE": cv2.SOLVEPNP_IPPE_SQUARE,
    "SQPNP": cv2.SOLVEPNP_SQPNP,
    "HOMOGRAPHY": "HOMOGRAPHY",
}


def image_points_from_corners(corners):
    return corners[0].reshape(4, 2).astype(np.float64)


def solve_tag_pnp(corners, K, tag_size, dist_coeffs=None, flags="ITERATIVE"):
    """Solve tag pose and return the project-standard measurement dict."""
    obj_points = tag_object_points(tag_size)
    img_points = image_points_from_corners(corners)
    pnp_flag = PNP_FLAGS.get(flags, cv2.SOLVEPNP_ITERATIVE)
    success, rvec, tvec = cv2.solvePnP(
        obj_points, img_points, K, dist_coeffs_array(dist_coeffs),
        flags=pnp_flag)

    if not success:
        return {"distance_m": None, "rvec": None, "tvec": None}
    return {
        "distance_m": float(np.linalg.norm(tvec)),
        "rvec": rvec.flatten().tolist(),
        "tvec": tvec.flatten().tolist(),
    }


def _homography_dlt(img_pts, obj_pts_2d):
    """DLT 求单应矩阵 H (3x3)。img_pts/obj_pts_2d: (4,2) numpy array。"""
    A = np.zeros((8, 9), dtype=np.float64)
    for i in range(4):
        u, v = img_pts[i]
        X, Y = obj_pts_2d[i]
        A[2 * i] = [0, 0, 0, -X, -Y, -1, v * X, v * Y, v]
        A[2 * i + 1] = [X, Y, 1, 0, 0, 0, -u * X, -u * Y, -u]
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def _decompose_homography(H, K):
    """Faugeras 单应分解：H → R, t。
    H: (3,3) 单应矩阵, K: (3,3) 相机内参
    返回: R (3,3), t (3,)
    """
    K_inv = np.linalg.inv(K)
    A = K_inv @ H
    a1, a2, a3 = A[:, 0], A[:, 1], A[:, 2]
    lam = 1.0 / np.linalg.norm(a1)
    r1 = lam * a1
    r2 = lam * a2
    r3 = np.cross(r1, r2)
    R = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        R_ortho = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    t = lam * a3
    # 确保 tz > 0 (tag 在相机前方)
    if t[2] < 0:
        t = -t
        R_ortho[:, :2] = -R_ortho[:, :2]
    return R_ortho, t


def solve_pose_homography(corners, K, tag_size, dist_coeffs=None, **_):
    """DLT + Faugeras 分解：纯手写单应分解位姿解算。

    针对平面正方形 AprilTag 的闭式解，替代通用 PnP 迭代。
    速度: < 0.5 ms (RPi4)，比 IPPE_SQUARE 快 2–6 倍。
    """
    S = tag_size
    obj_2d = np.array([
        [-S / 2, S / 2],   # TL
        [S / 2, S / 2],    # TR
        [S / 2, -S / 2],   # BR
        [-S / 2, -S / 2],  # BL
    ], dtype=np.float64)
    img_pts = image_points_from_corners(corners)
    dc = dist_coeffs_array(dist_coeffs)
    if dc is not None:
        img_pts = cv2.undistortPoints(
            img_pts.reshape(-1, 1, 2), K, dc, P=K
        ).reshape(4, 2)

    H = _homography_dlt(img_pts, obj_2d)
    R, t = _decompose_homography(H, K)

    rvec, _ = cv2.Rodrigues(R)
    err, _ = compute_reprojection_error(corners, rvec, t.reshape(3, 1), K, tag_size, dc)
    # Faugeras 快速路径仅产出单组解，大角度/高畸变时精度下降。
    # 当重投影误差过高时回退到 ITERATIVE PnP（利用其非线性优化能力）。
    if err > 2.0:
        fallback = solve_tag_pnp(corners, K, tag_size, dist_coeffs=dist_coeffs,
                                 flags="ITERATIVE")
        if fallback["distance_m"] is not None:
            fallback["quat"] = rvec_to_quat(np.array(fallback["rvec"])).tolist()
            return fallback
    # Fallback failed or error within tolerance — return homography result
    q = rvec_to_quat(rvec)
    return {
        "distance_m": float(np.linalg.norm(t)),
        "rvec": rvec.flatten().tolist(),
        "tvec": t.tolist(),
        "quat": q.tolist(),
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


def quat_to_euler_deg(q):
    q = quat_normalize(q)
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = np.degrees(np.copysign(np.pi / 2.0, sinp))
    else:
        pitch = np.degrees(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.degrees(np.arctan2(siny_cosp, cosy_cosp))
    return float(roll), float(pitch), float(yaw)


def solve_pose_stable(corners, K, tag_size, dist_coeffs, previous_pose=None,
                      flag="IPPE_SQUARE", max_rot_jump=45.0,
                      max_trans_jump=0.20, held_count=0):
    """Solve pose with IPPE candidate selection and optional temporal hold.

    Args:
        held_count: consecutive frames the pose has been held.
                    When >= MAX_CONSECUTIVE_HOLD, forces acceptance of the
                    lowest-error candidate even if it exceeds jump thresholds.
    """
    if flag == "HOMOGRAPHY":
        return solve_pose_homography(corners, K, tag_size, dist_coeffs)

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
                        temporal = TEMPORAL_ROT_WEIGHT * rot + TEMPORAL_TRANS_WEIGHT * trans
                    candidates.append((
                        not jump_ok, err + temporal, err, rvec, tvec, q,
                        len(rvecs), rot, trans))
                if candidates:
                    candidates.sort(key=lambda item: (item[0], item[1]))
                    jump_rejected, _, err, rvec, tvec, q, count, rot, trans = candidates[0]
                    if jump_rejected and previous_pose is not None:
                        if held_count < MAX_CONSECUTIVE_HOLD:
                            prev_q, prev_t = previous_pose
                            prev_r = quat_to_rvec(prev_q)
                            return {
                                "distance_m": float(np.linalg.norm(prev_t)),
                                "rvec": prev_r.flatten().tolist(),
                                "tvec": prev_t.flatten().tolist(),
                                "quat": prev_q.tolist(),
                                "reproj_err": err,
                                "candidates": count,
                                "held": True,
                                "held_count": held_count + 1,
                                "jump_rot_deg": rot,
                                "jump_trans_m": trans,
                            }
                        # Recovery: forced accept after consecutive rejections
                    return {
                        "distance_m": float(np.linalg.norm(tvec)),
                        "rvec": rvec.flatten().tolist(),
                        "tvec": tvec.flatten().tolist(),
                        "quat": q.tolist(),
                        "reproj_err": err,
                        "candidates": count,
                        "held": False,
                        "held_count": 0,
                        "jump_rot_deg": rot,
                        "jump_trans_m": trans,
                    }
        except cv2.error:
            pass

    res = solve_tag_pnp(corners, K, tag_size, dist_coeffs=dist_coeffs,
                        flags="ITERATIVE")
    if res["distance_m"] is None:
        return res
    rvec = np.array(res["rvec"], dtype=np.float64).reshape(3, 1)
    tvec = np.array(res["tvec"], dtype=np.float64).reshape(3, 1)
    err, _ = compute_reprojection_error(corners, rvec, tvec, K, tag_size, dc)
    res["reproj_err"] = err
    res["candidates"] = 1
    res["quat"] = rvec_to_quat(rvec).tolist()
    res["held"] = False
    res["held_count"] = 0
    res["jump_rot_deg"] = 0.0
    res["jump_trans_m"] = 0.0
    return res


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
            self.quat = quat_linear_blend(self.quat, quat, a)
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

