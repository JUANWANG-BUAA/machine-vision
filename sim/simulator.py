"""
Apriltag 单目视觉仿真器
========================
极简实现：输入世界坐标系6DOF位姿，输出PNG图像 + JSON真值标注

坐标系约定（全项目保持一致）：
- 世界坐标系 {W}: 原点=Tag中心, X向右, Y向上, Z垂直Tag平面向外（指向相机）
- 相机坐标系 {C}: X向右, Y向下, Z指向场景（光轴方向）
- 图像坐标系: u向右, v向下
- 零姿态 (yaw=pitch=roll=0): 相机在Tag正前方，光轴穿过Tag中心

欧拉角映射（用户直觉）：
- Yaw:   水平左右转  -> 绕世界 Y_W 轴旋转
- Pitch: 上下俯仰    -> 绕世界 X_W 轴旋转
- Roll:  绕光轴旋转  -> 绕世界 Z_W 轴旋转
"""

import cv2
import numpy as np
import json
import os
import math
from config import get_config


def make_tag_image(tag_id=0, family=None, px_size=400):
    """生成AprilTag图像

    Args:
        tag_id: 标签ID
        family: 标签族（OpenCV常量或字符串）
        px_size: 输出图像尺寸
    """
    if family is None:
        family = get_config().tag.family
    elif isinstance(family, str):
        # 如果传入字符串，转换为OpenCV常量
        from config import TagConfig
        family = TagConfig.TAG_FAMILIES.get(family, family)

    dictionary = cv2.aruco.getPredefinedDictionary(family)
    tag_img = cv2.aruco.generateImageMarker(dictionary, tag_id, px_size)
    if len(tag_img.shape) == 2:
        tag_img = cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR)
    return tag_img


def euler_to_R(yaw_deg, pitch_deg, roll_deg):
    """欧拉角转旋转矩阵

    逆函数: vision.geometry.rotation_to_euler_deg — 修改此处必须同步修改彼处。

    Args:
        yaw_deg: 偏航角（度）
        pitch_deg: 俯仰角（度）
        roll_deg: 滚转角（度）
    Returns:
        R: 3x3旋转矩阵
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


def project_corners(tag_size, K, R, t):
    """将3D角点投影到2D图像坐标

    Args:
        tag_size: 标签尺寸
        K: 相机内参矩阵
        R: 旋转矩阵
        t: 平移向量
    Returns:
        uv: 2D角点坐标
        corners_3d: 3D角点坐标
        Z_C: 深度值
    """
    S = tag_size
    corners_3d = np.array([
        [-S/2, S/2, 0],
        [S/2, S/2, 0],
        [S/2, -S/2, 0],
        [-S/2, -S/2, 0]
    ], dtype=np.float64)
    corners_cam = (R @ (corners_3d - t).T).T
    Z_C = corners_cam[:, 2]
    # 保护除零
    Z_C = np.maximum(Z_C, 1e-8)
    uv = (K @ corners_cam.T).T
    uv = uv[:, :2] / Z_C[:, None]
    return uv, corners_3d, Z_C


def check_valid(corners_2d, Z_C, image_size, min_edge_px=20, min_depth=0.01):
    """检查投影是否有效

    Args:
        corners_2d: 2D角点坐标
        Z_C: 深度值
        image_size: 图像尺寸 (W, H)
        min_edge_px: 最小边长（像素）
        min_depth: 最小深度（米）
    Returns:
        valid: 是否有效
        reasons: 无效原因
        edge_lens: 边长列表
    """
    W, H = image_size
    valid = True
    reasons = {}

    if np.any(Z_C <= min_depth):
        valid = False
        reasons["depth"] = False
    else:
        reasons["depth"] = True

    u, v = corners_2d[:, 0], corners_2d[:, 1]
    in_frame = np.all((u >= 0) & (u < W) & (v >= 0) & (v < H))
    reasons["in_frame"] = bool(in_frame)
    if not in_frame:
        valid = False

    edge_lens = [
        np.linalg.norm(corners_2d[0] - corners_2d[1]),
        np.linalg.norm(corners_2d[1] - corners_2d[2]),
        np.linalg.norm(corners_2d[2] - corners_2d[3]),
        np.linalg.norm(corners_2d[3] - corners_2d[0]),
    ]
    w_min = min(edge_lens)
    w_avg = np.mean(edge_lens)
    reasons["min_edge_px"] = float(w_min)
    reasons["avg_edge_px"] = float(w_avg)
    if w_min < min_edge_px:
        valid = False
        reasons["scale_ok"] = False
    else:
        reasons["scale_ok"] = True
    return valid, reasons, edge_lens


def render_tag(tag_img, corners_2d, image_size, bg_color=(128, 128, 128)):
    """将标签图像渲染到指定位置

    Args:
        tag_img: 标签图像
        corners_2d: 2D角点坐标
        image_size: 输出图像尺寸
        bg_color: 背景颜色
    """
    W, H = image_size
    h, w = tag_img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst = corners_2d.astype(np.float32)
    H_mat, status = cv2.findHomography(src, dst)
    if H_mat is None:
        return None
    canvas = np.full((H, W, 3), bg_color, dtype=np.uint8)
    warped = cv2.warpPerspective(tag_img, H_mat, (W, H),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
    mask = np.zeros((H, W), dtype=np.uint8)
    pts = dst.reshape(-1, 1, 2).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def simulate(x, y, z, yaw, pitch, roll,
             tag_size=None, tag_id=0,
             K=None, image_size=None,
             tag_img=None, config=None):
    """仿真生成AprilTag图像

    Args:
        x, y, z: 相机在世界坐标系中的位置
        yaw, pitch, roll: 欧拉角（度）
        tag_size: 标签尺寸（可选，默认从配置读取）
        tag_id: 标签ID
        K: 相机内参（可选，默认从配置读取）
        image_size: 图像尺寸（可选，默认从配置读取）
        tag_img: 预生成的标签图像（可选）
        config: 配置对象（可选）
    Returns:
        img: 生成的图像（valid=False时为None）
        annot: 标注字典
    """
    if config is None:
        config = get_config()

    if tag_size is None:
        tag_size = config.tag.size
    if K is None:
        K = config.camera.K
    if image_size is None:
        image_size = config.camera.image_size

    if tag_img is None:
        tag_img = make_tag_image(tag_id, family=config.tag.family)

    t = np.array([x, y, z], dtype=np.float64)
    R = euler_to_R(yaw, pitch, roll)
    corners_2d, corners_3d, Z_C = project_corners(tag_size, K, R, t)

    # 正面朝向检查
    front_facing_threshold = config.simulator.front_facing_threshold
    front_facing = R[2, 2] < -math.cos(front_facing_threshold)

    valid, reasons, edge_lens = check_valid(
        corners_2d, Z_C, image_size,
        min_edge_px=config.simulator.min_edge_px,
        min_depth=config.simulator.min_depth
    )
    reasons["front_facing"] = bool(front_facing)
    if not front_facing:
        valid = False

    w_avg = float(np.mean(edge_lens))
    dist = float(np.linalg.norm(t))
    z_depth = float(-(R @ t)[2])

    img = None
    if valid:
        img = render_tag(tag_img, corners_2d, image_size,
                        bg_color=config.simulator.background_color)

    rvec_gt, _ = cv2.Rodrigues(R)
    annot = {
        "pose_world": {
            "position_m": {"x": float(x), "y": float(y), "z": float(z)},
            "orientation_deg": {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)},
            "distance_euclidean_m": dist,
            "distance_depth_m": z_depth,
        },
        "rotation_cam": {
            "rvec": rvec_gt.flatten().tolist(),
        },
        "projection": {
            "corners_2d": corners_2d.tolist(),
            "avg_edge_px": w_avg,
        },
        "validity": reasons,
        "valid": valid,
    }
    return img, annot


def simulate_multi(tag_specs, K=None, image_size=None, config=None):
    """Render multiple AprilTags on a single canvas.

    Args:
        tag_specs: list of dicts, each with keys:
            x, y, z, yaw, pitch, roll, tag_id
        K: camera intrinsics (optional, from config if None)
        image_size: output image size (optional, from config if None)
        config: config object (optional)

    Returns:
        img: rendered image (BGR uint8), or None if all tags invalid
        annot: annotation dict with "tags" array and "valid" flag
    """
    if config is None:
        config = get_config()

    if K is None:
        K = config.camera.K
    if image_size is None:
        image_size = config.camera.image_size

    W, H = image_size
    tag_size = config.tag.size
    bg_color = tuple(config.simulator.background_color)
    canvas = np.full((H, W, 3), bg_color, dtype=np.uint8)

    # Render each tag individually to get projections, then sort by depth
    tag_results = []
    for spec in tag_specs:
        tid = spec.get("tag_id", 0)
        x, y, z = spec["x"], spec["y"], spec["z"]
        yaw = spec.get("yaw", 0)
        pitch = spec.get("pitch", 0)
        roll = spec.get("roll", 0)

        t = np.array([x, y, z], dtype=np.float64)
        R = euler_to_R(yaw, pitch, roll)
        corners_2d, corners_3d, Z_C = project_corners(tag_size, K, R, t)
        avg_z = float(np.mean(Z_C))

        front_facing = R[2, 2] < -math.cos(config.simulator.front_facing_threshold)
        valid, reasons, edge_lens = check_valid(
            corners_2d, Z_C, image_size,
            min_edge_px=config.simulator.min_edge_px,
            min_depth=config.simulator.min_depth,
        )
        reasons["front_facing"] = bool(front_facing)
        if not front_facing:
            valid = False

        w_avg = float(np.mean(edge_lens))
        dist = float(np.linalg.norm(t))
        z_depth = float(-(R @ t)[2])
        rvec_gt, _ = cv2.Rodrigues(R)

        tag_results.append({
            "spec": spec,
            "corners_2d": corners_2d,
            "avg_z": avg_z,
            "valid": valid,
            "tag_img": make_tag_image(tid, family=config.tag.family),
            "annot": {
                "tag_id": tid,
                "pose_world": {
                    "position_m": {"x": float(x), "y": float(y), "z": float(z)},
                    "orientation_deg": {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)},
                    "distance_euclidean_m": dist,
                    "distance_depth_m": z_depth,
                },
                "rotation_cam": {
                    "rvec": rvec_gt.flatten().tolist(),
                },
                "projection": {
                    "corners_2d": corners_2d.tolist(),
                    "avg_edge_px": w_avg,
                },
                "validity": reasons,
                "valid": valid,
            },
        })

    # Sort back-to-front so closer tags paint over farther ones
    tag_results.sort(key=lambda tr: tr["avg_z"])

    tags_annot = []
    any_valid = False
    for tr in tag_results:
        tags_annot.append(tr["annot"])
        if tr["valid"]:
            any_valid = True
            tag_rendered = render_tag(tr["tag_img"], tr["corners_2d"], image_size, bg_color=bg_color)
            if tag_rendered is not None:
                # Use the convex hull of projected corners as mask (avoids threshold issues with bg_color)
                mask = np.zeros((H, W), dtype=np.uint8)
                pts = tr["corners_2d"].reshape(-1, 1, 2).astype(np.int32)
                cv2.fillConvexPoly(mask, pts, 255)
                canvas[mask > 0] = tag_rendered[mask > 0]

    img = canvas if any_valid else None
    annot = {"tags": tags_annot, "valid": any_valid}
    return img, annot


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AprilTag仿真器")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子 (覆盖配置文件)")
    args = parser.parse_args()

    config = get_config(args.config)
    if args.seed is not None:
        config.set_override("simulator.random_seed", args.seed)
    tag_img = make_tag_image(0, family=config.tag.family)

    test_cases = [
        (0, 0, 1.0, 0, 0, 0),
        (0.3, 0, 1.2, 15, 0, 0),
        (0, 0.2, 0.8, 0, -10, 5),
        (1.0, 0, 1.0, -45, 0, 0),
        (1.0, 0, 1.0, -45, 15, 0),
    ]

    out_dir = "data/images"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  AprilTag Simulator")
    print(f"  Tag family: {config.tag.family_name}")
    print(f"  Tag size: {config.tag.size} m")
    print(f"  Output: {out_dir}")
    print("=" * 60)

    for i, (x, y, z, yaw, pitch, roll) in enumerate(test_cases):
        img, annot = simulate(x, y, z, yaw, pitch, roll,
                             tag_img=tag_img, config=config)
        print(f"Case {i}: valid={annot['valid']}, "
              f"front={annot['validity']['front_facing']}, "
              f"dist={annot['pose_world']['distance_euclidean_m']:.3f}, "
              f"edge_px={annot['projection']['avg_edge_px']:.1f}")
        if img is not None:
            cv2.imwrite(os.path.join(out_dir, f"test_{i:03d}.png"), img)
            with open(os.path.join(out_dir, f"test_{i:03d}.json"), "w") as f:
                json.dump(annot, f, indent=2)

    print(f"\nDone. Check {out_dir}/")

    # ── Multi-tag test image: 3 tags (ID 0-2) on one canvas ──
    multi_dir = "data/images_multi"
    os.makedirs(multi_dir, exist_ok=True)

    multi_specs = [
        {"tag_id": 0, "x": -0.15, "y": 0.0, "z": 1.0, "yaw": 0, "pitch": 0, "roll": 0},
        {"tag_id": 1, "x":  0.0,  "y": 0.0, "z": 1.0, "yaw": 0, "pitch": 0, "roll": 0},
        {"tag_id": 2, "x":  0.15, "y": 0.0, "z": 1.0, "yaw": 0, "pitch": 0, "roll": 0},
    ]

    img_multi, annot_multi = simulate_multi(multi_specs, config=config)
    print(f"\n  Multi-tag: valid={annot_multi['valid']}, {len(annot_multi['tags'])} tags")
    if img_multi is not None:
        cv2.imwrite(os.path.join(multi_dir, "multi_test_000.png"), img_multi)
        with open(os.path.join(multi_dir, "multi_test_000.json"), "w") as f:
            json.dump(annot_multi, f, indent=2)
        print(f"  Saved: {multi_dir}/multi_test_000.png")
    else:
        print(f"  [FAIL] No valid tags in multi-tag scene")
