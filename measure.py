"""
测距 / 位姿估计算法注册表
========================
每个算法遵循统一接口: corners + K + tag_size → {"distance_m", "rvec", "tvec"}

添加新算法只需:
  1. 定义 measure_xxx(corners, K, tag_size) 函数
  2. 调用 register("xxx", measure_xxx, gt="eucl"|"depth")
  3. 快速测试: python measure.py --image path.png
  4. 运行管线即可自动评估

内置算法:
  pixel_ratio         — Z = f*S/w_avg (针孔模型基线, gt=depth)
  baseline_geom_mean  — 几何平均基线，实验对照组 (gt=depth)
  pnp                 — solvePnP 位姿解算 (gt=eucl)
"""

import math
import cv2
import numpy as np
from config import get_config
from vision.pnp import PNP_FLAGS, solve_pose_homography, solve_tag_pnp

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
    METHODS[name] = {"fn": fn, "gt": gt}


# ── PnP标志映射 ──────────────────────────────────────────

# ── 内置算法 ───────────────────────────────────────────

def measure_pixel_ratio(corners, K, tag_size, dist_coeffs=None, **_):
    """Level 1: 像素比率法  Z = f * S / w_avg

    适用于正面标签，倾斜时误差增大。
    GT 对照: Z 轴深度 (gt="depth")
    """
    c = corners[0].reshape(4, 2)
    edge_lens = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    w_avg = float(np.mean(edge_lens))
    if w_avg < 1e-6:
        return {"distance_m": None, "rvec": None, "tvec": None,
                "edge_lens": edge_lens, "avg_edge_px": w_avg}
    f = (K[0, 0] + K[1, 1]) / 2
    Z = float(f * tag_size / w_avg)
    return {"distance_m": Z, "rvec": None, "tvec": None,
            "edge_lens": edge_lens, "avg_edge_px": w_avg}


def measure_baseline_geom_mean(corners, K, tag_size, dist_coeffs=None, **_):
    """[实验对照组] 几何平均基线  Z = f * S / sqrt(h_edges * v_edges)

    取上下边均值和左右边均值的几何平均作为等效边长。
    **无透视补偿理论依据** — sqrt(h*v) 不会消除透视缩短效应。
    保留此算法仅作为 pixel_ratio 的对照基线，实际应用请使用 pnp 或 homography。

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


def measure_pnp(corners, K, tag_size, dist_coeffs=None, flags="ITERATIVE", **_):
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


# ── 带配置的算法包装器 ──────────────────────────────────

def _configured_pnp(corners, K, tag_size, dist_coeffs=None, config=None):
    """PnP算法，从配置读取求解方法标志"""
    cfg = config or get_config()
    flags = cfg.algorithms.get_flag("pnp", "ITERATIVE")
    return measure_pnp(corners, K, tag_size, dist_coeffs=dist_coeffs, flags=flags)


# ── 注册内置算法 ───────────────────────────────────────
register("pixel_ratio", measure_pixel_ratio, gt="depth")
register("baseline_geom_mean", measure_baseline_geom_mean, gt="depth")
register("pnp", _configured_pnp, gt="eucl")
register("homography", solve_pose_homography, gt="eucl")


if __name__ == "__main__":
    import argparse
    import json
    import os
    import sys

    from _console import ensure_utf8_stdout
    ensure_utf8_stdout()

    parser = argparse.ArgumentParser(description="AprilTag 算法单图测试")
    parser.add_argument("--image", required=True, help="输入图像路径")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--profile", default=None,
                        help="真实相机标定文件，取代配置内嵌的内参")
    args = parser.parse_args()

    cfg = get_config(args.config)

    # 加载图像（先读图，再缩放 profile K）
    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] 无法读取图像: {args.image}")
        sys.exit(1)

    # 加载 camera profile（如有）
    dist_coeffs = None
    if args.profile:
        from vision.camera import CameraSession
        session = CameraSession.from_profile(args.profile)
        h, w = img.shape[:2]
        K = session.profile.get_scaled_K(w, h)
        dist_coeffs = session.profile.dist_coeffs
        print(f"\n  Camera profile: {session.name} ({session.profile.image_width}x{session.profile.image_height})")
    else:
        session = None
        K = cfg.camera.K

    # 检测
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.tag.family)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    detected = ids is not None and len(ids) > 0

    print(f"\n{'='*60}")
    print(f"  measure.py — 单图测试")
    print(f"  Image: {args.image}")
    profile_tag = f"  Profile: {session.name}" if session else ""
    print(f"  K    : fx={K[0,0]:.0f} fy={K[1,1]:.0f} cx={K[0,2]:.0f} cy={K[1,2]:.0f} {profile_tag}")
    print(f"  Tag  : {cfg.tag.family_name}, size={cfg.tag.size:.3f}m")
    print(f"{'='*60}")

    # Load GT (synthetic mode only — supports single-tag and multi-tag JSON)
    gt_path = os.path.splitext(args.image)[0] + ".json"
    gt_eucl = gt_depth = None
    if session is None and os.path.exists(gt_path):
        with open(gt_path) as f:
            gt_raw = json.load(f)
        # Handle multi-tag GT format: use first valid tag
        if "tags" in gt_raw:
            for tag_gt in gt_raw["tags"]:
                if tag_gt.get("valid", True):
                    gt_raw = tag_gt  # re-point to single-tag structure
                    break
        if "pose_world" in gt_raw:
            gt_eucl = gt_raw["pose_world"]["distance_euclidean_m"]
            gt_depth = gt_raw["pose_world"].get("distance_depth_m", gt_eucl)

    if not detected:
        print(f"\n  [FAIL] 未检测到 AprilTag")
        sys.exit(0)

    enabled = cfg.algorithms.get_enabled()
    n_tags = len(ids)

    for tag_idx in range(n_tags):
        if n_tags > 1:
            print(f"\n  {'─' * 56}")
            print(f"  Tag {tag_idx + 1}/{n_tags}")
            print(f"  {'─' * 56}")

        tag_corners = [corners[tag_idx]]  # single-element list for algorithm interface
        c = corners[tag_idx].reshape(4, 2)
        w_avg = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))

        if gt_eucl is not None:
            print(f"\n  Tag ID  : {int(ids[tag_idx][0])}")
            print(f"  GT      : 欧几={gt_eucl:.3f}m  深度={gt_depth:.3f}m")
        else:
            print(f"\n  Tag ID  : {int(ids[tag_idx][0])}  (无 GT 文件)")
        print(f"  Corners : TL=({c[0][0]:.0f},{c[0][1]:.0f})  TR=({c[1][0]:.0f},{c[1][1]:.0f})"
              f"  BR=({c[2][0]:.0f},{c[2][1]:.0f})  BL=({c[3][0]:.0f},{c[3][1]:.0f})")
        print(f"  Avg edge: {w_avg:.1f}px")
        print()

        # 运行所有已注册算法
        for name in enabled:
            if name not in METHODS:
                continue
            info = METHODS[name]
            mr = info["fn"](tag_corners, K, cfg.tag.size, dist_coeffs=dist_coeffs)
            dist = mr["distance_m"]

            gt_type = info.get("gt", "eucl")
            gt_val = gt_eucl if gt_type == "eucl" else gt_depth
            err = abs(dist - gt_val) / gt_val * 100 if (dist is not None and gt_val and gt_val > 0) else None

            dist_s = f"{dist:.4f}m" if dist is not None else "FAILED"
            err_s = f"  err={err:.2f}%" if err is not None else ""
            print(f"  [{name:>28s}] {dist_s}{err_s}")
    print()
