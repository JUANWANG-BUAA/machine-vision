"""release 包内部的 PnP 位姿估计工具。"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .schemas import PoseResult


PNP_FLAGS = {
    "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
    "P3P": cv2.SOLVEPNP_P3P,
    "AP3P": cv2.SOLVEPNP_AP3P,
    "IPPE": cv2.SOLVEPNP_IPPE,
    "IPPE_SQUARE": cv2.SOLVEPNP_IPPE_SQUARE,
    "SQPNP": cv2.SOLVEPNP_SQPNP,
}


def tag_object_points(tag_size_m: float) -> np.ndarray:
    """返回标签四个 3D 角点，顺序固定为 TL/TR/BR/BL。"""
    s = float(tag_size_m)
    return np.array([
        [-s / 2.0,  s / 2.0, 0.0],
        [ s / 2.0,  s / 2.0, 0.0],
        [ s / 2.0, -s / 2.0, 0.0],
        [-s / 2.0, -s / 2.0, 0.0],
    ], dtype=np.float64)


def _dist_coeffs(dist_coeffs: Optional[np.ndarray]):
    """把空畸变参数规范化为 OpenCV 可接受的 None。"""
    if dist_coeffs is None:
        return None
    arr = np.asarray(dist_coeffs, dtype=np.float64)
    if arr.size == 0:
        return None
    return arr


def reprojection_error(corners, rvec, tvec, K, tag_size_m, dist_coeffs=None) -> float:
    """计算检测角点与 PnP 重投影角点的平均像素误差。"""
    projected, _ = cv2.projectPoints(
        tag_object_points(tag_size_m), rvec, tvec, K, _dist_coeffs(dist_coeffs)
    )
    projected = projected.reshape(4, 2)
    detected = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    return float(np.mean(np.linalg.norm(detected - projected, axis=1)))


def solve_pose(corners, K, tag_size_m: float, pnp_flag: str,
               dist_coeffs=None) -> PoseResult:
    """用 solvePnP 从 2D 角点恢复标签相对相机的 6DOF 位姿。"""
    obj_points = tag_object_points(tag_size_m)
    img_points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    flag = PNP_FLAGS.get(pnp_flag, cv2.SOLVEPNP_IPPE_SQUARE)
    dc = _dist_coeffs(dist_coeffs)

    try:
        success, rvec, tvec = cv2.solvePnP(
            obj_points, img_points, K, dc, flags=flag
        )
    except cv2.error as exc:
        return PoseResult(
            ok=False,
            distance_m=None,
            depth_m=None,
            tvec=None,
            rvec=None,
            reprojection_error_px=None,
            pnp_flag=pnp_flag,
            error=str(exc),
        )

    if not success:
        return PoseResult(
            ok=False,
            distance_m=None,
            depth_m=None,
            tvec=None,
            rvec=None,
            reprojection_error_px=None,
            pnp_flag=pnp_flag,
            error="solvePnP failed",
        )

    err = reprojection_error(img_points, rvec, tvec, K, tag_size_m, dc)
    t = tvec.reshape(3)
    return PoseResult(
        ok=True,
        distance_m=float(np.linalg.norm(t)),
        # depth_m 是相机坐标系 Z 方向深度，小车前进/停车通常更关心这个值。
        depth_m=float(t[2]),
        tvec=t.tolist(),
        rvec=rvec.reshape(3).tolist(),
        reprojection_error_px=err,
        pnp_flag=pnp_flag,
        error=None,
    )
