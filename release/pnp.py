"""release 包内部的 PnP 位姿估计薄包装。"""

from __future__ import annotations

import numpy as np

from vision.pnp import PoseSmoother, quat_to_rvec, solve_pose_stable

from .schemas import PoseResult


def _aruco_corners(corners):
    return [np.asarray(corners, dtype=np.float64).reshape(1, 4, 2)]


def solve_pose(corners, K, tag_size_m: float, pose_config,
               dist_coeffs=None, smoother=None) -> PoseResult:
    """复用 vision.pnp 的稳定解算，并转换成 release 的输出结构。"""
    pnp_flag = pose_config.pnp_flag
    previous = smoother.previous_pose if pose_config.stable and smoother else None
    res = solve_pose_stable(
        _aruco_corners(corners),
        K,
        tag_size_m,
        dist_coeffs,
        previous_pose=previous,
        flag=pnp_flag,
        max_rot_jump=pose_config.max_rot_jump_deg,
        max_trans_jump=pose_config.max_trans_jump_m,
    )
    tvec = res.get("tvec")
    if res.get("distance_m") is None or tvec is None:
        return PoseResult(
            ok=False,
            distance_m=None,
            depth_m=None,
            tvec=None,
            rvec=None,
            reprojection_error_px=None,
            pnp_flag=pnp_flag,
            error=res.get("error") or "solvePnP failed",
        )

    if smoother and res.get("quat") is not None:
        quat, tmat = smoother.update(res["quat"], tvec)
        t = tmat.reshape(3)
        rvec = quat_to_rvec(quat).reshape(3).tolist()
        distance = float(np.linalg.norm(t))
    else:
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        rvec = res.get("rvec")
        distance = float(res["distance_m"])

    return PoseResult(
        ok=True,
        distance_m=distance,
        depth_m=float(t[2]),
        tvec=t.tolist(),
        rvec=rvec,
        reprojection_error_px=res.get("reproj_err"),
        pnp_flag=pnp_flag,
        candidates=res.get("candidates"),
        held=bool(res.get("held", False)),
        jump_rot_deg=res.get("jump_rot_deg"),
        jump_trans_m=res.get("jump_trans_m"),
        error=None,
    )
