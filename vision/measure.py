"""
测距 / 位姿估计算法注册表
========================
每个算法遵循统一接口: corners + K + tag_size → {"distance_m", "rvec", "tvec"}

添加新算法只需:
  1. 定义 measure_xxx(corners, K, tag_size) 函数
  2. 调用 register("xxx", measure_xxx, gt="eucl"|"depth")
  3. 运行管线即可自动评估

内置算法:
  pixel_ratio         — Z = f*S/w_avg (针孔模型基线, gt=depth)
  pixel_ratio_corrected — 边比几何平均补偿 (gt=depth)
  pnp                 — solvePnP 位姿解算 (gt=eucl)
"""

import math
import numpy as np
from vision.pnp import solve_tag_pnp

# ── 注册表 ─────────────────────────────────────────────
# name -> {"fn": callable, "gt": "eucl" | "depth"}
METHODS = {}


def register(name, fn, gt="eucl"):
    """注册测距算法。

    Args:
        name: 算法名称，结果存储为 results["distance_{name}"]
        fn:   签名 fn(corners, K, tag_size) -> dict
              corners: list[np.ndarray] — aruco detector 原始输出
              K: np.ndarray (3x3) — 相机内参
              tag_size: float — 标签物理尺寸 (米)
              返回: {"distance_m": float|None, "rvec": list|None, "tvec": list|None}
        gt:   对比的真值类型
              "eucl"  → 对比 distance_euclidean_m (欧几里得距离)
              "depth" → 对比 distance_depth_m (Z 轴深度)
    """
    if name in METHODS:
        raise ValueError(f"Method '{name}' already registered")
    if gt not in ("eucl", "depth"):
        raise ValueError(f"Invalid gt type: '{gt}'. Must be 'eucl' or 'depth'")
    METHODS[name] = {"fn": fn, "gt": gt}


# ── 内置算法 ───────────────────────────────────────────

def measure_pixel_ratio(corners, K, tag_size, dist_coeffs=None):
    """Level 1: 像素比率法  Z = f * S / w_avg

    适用于正面标签，倾斜时误差增大。
    GT 对照: Z 轴深度 (gt="depth")
    """
    c = corners[0].reshape(4, 2)
    edge_lens = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    w_avg = float(np.mean(edge_lens))
    if w_avg < 1e-6:
        return {"distance_m": None, "rvec": None, "tvec": None}
    f = (K[0, 0] + K[1, 1]) / 2
    Z = float(f * tag_size / w_avg)
    return {"distance_m": Z, "rvec": None, "tvec": None}


def measure_pixel_ratio_corrected(corners, K, tag_size, dist_coeffs=None):
    """Level 1b: 边比补偿法  Z = f * S / sqrt(h_edges * v_edges)

    标签倾斜时透视缩短效应导致四边形不等边。
    将上下边均值与左右边均值做几何平均，部分抵消透视效应。

    GT 对照: Z 轴深度 (gt="depth")
    """
    c = corners[0].reshape(4, 2)
    edge_lens = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    h_edges = (edge_lens[0] + edge_lens[2]) / 2
    v_edges = (edge_lens[1] + edge_lens[3]) / 2

    if h_edges < 1e-6 or v_edges < 1e-6:
        return {"distance_m": None, "rvec": None, "tvec": None}

    w_gm = math.sqrt(h_edges * v_edges)
    f = (K[0, 0] + K[1, 1]) / 2
    Z = float(f * tag_size / w_gm)
    return {"distance_m": Z, "rvec": None, "tvec": None}


def measure_pnp(corners, K, tag_size, dist_coeffs=None, flags="ITERATIVE"):
    """Level 3: PnP 位姿解算  cv2.solvePnP → ||tvec||

    完整 6DOF 位姿恢复。
    GT 对照: 欧几里得距离 (gt="eucl")

    Args:
        corners: 检测到的角点
        K: 相机内参矩阵
        tag_size: 标签尺寸
        dist_coeffs: 畸变系数列表或 None（仿真模式传 None，真实相机传标定值）
        flags: PnP求解方法 ("ITERATIVE", "P3P", "AP3P", "IPPE", "IPPE_SQUARE", "SQPNP")
    """
    return solve_tag_pnp(corners, K, tag_size,
                         dist_coeffs=dist_coeffs, flags=flags)


# ── 注册内置算法 ───────────────────────────────────────
register("pixel_ratio", measure_pixel_ratio, gt="depth")
register("pixel_ratio_corrected", measure_pixel_ratio_corrected, gt="depth")
register("pnp", measure_pnp, gt="eucl")

