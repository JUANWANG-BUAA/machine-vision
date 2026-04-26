"""
将检测全过程的中间量可视化输出到图片 + JSON
用法:  python visualize.py
输出:  data/debug/
"""

import cv2
import numpy as np
import json
import os
import argparse
from config import get_config
from detect_and_measure import detect_tag
from measure import METHODS

CORNER_LABELS = ["TL", "TR", "BR", "BL"]
CORNER_COLORS = [
    (0, 0, 255),     # TL - red
    (0, 165, 255),   # TR - orange
    (0, 255, 0),     # BR - green
    (255, 0, 255),   # BL - magenta
]


def draw_corners(img, corners_2d):
    """画四角点 + 标签 + 连线"""
    pts = corners_2d.astype(np.int32)
    for i in range(4):
        pt = tuple(pts[i])
        color = CORNER_COLORS[i]
        cv2.circle(img, pt, 8, color, -1)
        cv2.circle(img, pt, 8, (255, 255, 255), 2)
        cv2.putText(img, f"{CORNER_LABELS[i]}({corners_2d[i][0]:.0f},{corners_2d[i][1]:.0f})",
                    (pt[0] + 12, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    # 连线
    for i in range(4):
        cv2.line(img, tuple(pts[i]), tuple(pts[(i+1) % 4]), (0, 255, 255), 2)


def draw_edge_lengths(img, corners_2d):
    """在每条边中点标注像素长度"""
    for i in range(4):
        p1 = corners_2d[i]
        p2 = corners_2d[(i+1) % 4]
        mid = ((p1 + p2) / 2).astype(int)
        length = np.linalg.norm(p1 - p2)
        cv2.putText(img, f"{length:.0f}px", tuple(mid),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


def draw_center(img, corners_2d):
    """画标签中心"""
    center = np.mean(corners_2d, axis=0).astype(int)
    cv2.drawMarker(img, tuple(center), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(img, f"center({center[0]},{center[1]})", (center[0]+15, center[1]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return center


def draw_axes(img, rvec, tvec, K, length=0.08):
    """PnP 解出的坐标系: X-red, Y-green, Z-blue"""
    axis_pts = np.float64([[0,0,0], [length,0,0], [0,length,0], [0,0,length]])
    img_pts, _ = cv2.projectPoints(axis_pts, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2).astype(int)
    origin = tuple(img_pts[0])
    cv2.arrowedLine(img, origin, tuple(img_pts[1]), (0, 0, 255), 3, tipLength=0.12)
    cv2.arrowedLine(img, origin, tuple(img_pts[2]), (0, 255, 0), 3, tipLength=0.12)
    cv2.arrowedLine(img, origin, tuple(img_pts[3]), (255, 0, 0), 3, tipLength=0.12)
    cv2.putText(img, "X", tuple(img_pts[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.putText(img, "Y", tuple(img_pts[2]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.putText(img, "Z", tuple(img_pts[3]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)


def draw_info_panel(img, method_results, gt_eucl=None, gt_depth=None):
    """左上角信息面板，动态显示所有算法结果"""
    x0, y0, dy = 15, 30, 28
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thick = 2

    lines = []
    for mr in method_results:
        name = mr["name"]
        dist = mr["distance"]
        err = mr.get("err")
        dist_str = f"{dist:.4f} m" if dist is not None else "FAILED"
        color = (0, 255, 255) if dist is not None else (0, 0, 255)
        lines.append((f"[{name}] = {dist_str}", color))
        if err is not None:
            lines.append((f"  err = {err:.2f}%", (0, 200, 255)))

    if gt_eucl is not None:
        lines.append((f"GT Eucl  = {gt_eucl:.4f} m", (180, 180, 180)))
    if gt_depth is not None:
        lines.append((f"GT Depth = {gt_depth:.4f} m", (180, 180, 180)))

    h_panel = len(lines) * dy + 10
    overlay = img.copy()
    cv2.rectangle(overlay, (5, 5), (420, h_panel), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (x0, y0 + i * dy), font, scale, color, thick)


def draw_rejected(img, gray, config):
    """画出被拒绝的候选区域（灰色框）"""
    dictionary = cv2.aruco.getPredefinedDictionary(config.tag.family)
    params = cv2.aruco.DetectorParameters()
    det = cv2.aruco.ArucoDetector(dictionary, params)
    _, _, rejected = det.detectMarkers(gray)
    if rejected:
        for r in rejected:
            pts = r.reshape(-1, 2).astype(int)
            cv2.polylines(img, [pts], True, (100, 100, 100), 1)


def draw_tag_grid(img, corners_2d, tag_img, image_size):
    """在检测到的标签区域内叠加原始 tag 图案（半透明）"""
    W, H = image_size
    h, w = tag_img.shape[:2]
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = corners_2d.astype(np.float32)
    H_mat, _ = cv2.findHomography(src, dst)
    if H_mat is None:
        return
    warped = cv2.warpPerspective(tag_img, H_mat, (W, H),
                                 borderMode=cv2.BORDER_CONSTANT)
    mask_warped = cv2.warpPerspective(np.full((h,w),255, dtype=np.uint8),
                                       H_mat, (W, H))
    blended = img.copy()
    blended[mask_warped > 0] = cv2.addWeighted(
        img, 0.5, warped, 0.5, 0)[mask_warped > 0]
    # 仅在角点区域内替换
    pts = dst.reshape(-1,1,2).astype(np.int32)
    roi_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, pts, 255)
    img[roi_mask > 0] = blended[roi_mask > 0]


def process_one(image_path, gt_path, tag_img, config):
    """处理单张图片，返回 (annotated_image, intermediate_dict)"""
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    image_size = config.camera.image_size
    W, H = image_size
    K = config.camera.K
    tag_size = config.tag.size

    # 检测
    corners, ids = detect_tag(img, config=config)
    detected = ids is not None and len(ids) > 0

    intermediate = {
        "file": os.path.basename(image_path),
        "image_size": [W, H],
        "detected": detected,
    }

    # 被拒绝区域
    draw_rejected(img, gray, config)

    if not detected:
        cv2.putText(img, "NO TAG DETECTED", (W//2-200, H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        intermediate["tag_id"] = None
        intermediate["corners"] = None
        return img, intermediate

    c = corners[0].reshape(4, 2)
    intermediate["tag_id"] = int(ids[0][0])
    intermediate["corners"] = c.tolist()

    # 边长
    edge_lens = [float(np.linalg.norm(c[i] - c[(i+1)%4])) for i in range(4)]
    w_avg = float(np.mean(edge_lens))
    intermediate["edge_lens_px"] = edge_lens
    intermediate["avg_edge_px"] = w_avg

    # 标签中心
    center = np.mean(c, axis=0)
    intermediate["center_px"] = center.tolist()

    # 加载 Ground truth
    gt_eucl = None
    gt_depth = None
    gt_corners = None
    if os.path.exists(gt_path):
        with open(gt_path, "r") as f:
            gt_raw = json.load(f)
        gt_eucl = gt_raw["pose_world"]["distance_euclidean_m"]
        gt_depth = gt_raw["pose_world"].get("distance_depth_m", gt_eucl)
        gt_corners = gt_raw["projection"]["corners_2d"]
        intermediate["gt_eucl"] = gt_eucl
        intermediate["gt_depth"] = gt_depth

    # 遍历所有已注册算法
    method_results = []
    rvec_for_axes = None
    tvec_for_axes = None

    for method_name in config.algorithms.get_enabled():
        if method_name not in METHODS:
            continue
        method_info = METHODS[method_name]
        mr = method_info["fn"](corners, K, tag_size)
        dist = mr["distance_m"]
        intermediate[f"distance_{method_name}"] = dist

        # 保存第一个可用的位姿用于画坐标轴
        if rvec_for_axes is None and mr.get("rvec") is not None:
            rvec_for_axes = np.array(mr["rvec"], dtype=np.float64).reshape(3, 1)
            tvec_for_axes = np.array(mr["tvec"], dtype=np.float64).reshape(3, 1)
            intermediate["rvec"] = mr["rvec"]
            intermediate["tvec"] = mr["tvec"]

        # 计算误差
        gt_type = method_info.get("gt", "eucl")
        gt_val = gt_eucl if gt_type == "eucl" else gt_depth
        err = None
        if dist is not None and gt_val is not None and gt_val > 0:
            err = abs(dist - gt_val) / gt_val * 100
        intermediate[f"err_{method_name}"] = err

        method_results.append({
            "name": method_name,
            "distance": dist,
            "err": err,
        })

    # ── 绘制 ─────────────────────────────────────
    if gt_corners:
        gt_pts = np.array(gt_corners, dtype=np.int32)
        for i in range(4):
            cv2.line(img, tuple(gt_pts[i]), tuple(gt_pts[(i+1)%4]), (120,120,120), 1, cv2.LINE_AA)

    draw_tag_grid(img, c, tag_img, image_size)
    draw_corners(img, c)
    draw_edge_lengths(img, c)
    draw_center(img, c)

    if rvec_for_axes is not None:
        draw_axes(img, rvec_for_axes, tvec_for_axes, config.camera.K)

    draw_info_panel(img, method_results, gt_eucl=gt_eucl, gt_depth=gt_depth)

    return img, intermediate


def run(dataset_dir=None, out_dir=None, max_images=None, config=None):
    if config is None:
        config = get_config()

    if dataset_dir is None:
        dataset_dir = config.pipeline.input_dir
    if out_dir is None:
        out_dir = config.pipeline.debug_dir

    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(dataset_dir, "sample_list.json"), "r") as f:
        samples = json.load(f)

    tag_img = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(config.tag.family), 0, 400)
    if len(tag_img.shape) == 2:
        tag_img = cv2.cvtColor(tag_img, cv2.COLOR_GRAY2BGR)

    if max_images:
        samples = samples[:max_images]

    all_intermediates = {}
    for idx, name in enumerate(samples):
        img_path = os.path.join(dataset_dir, name + ".png")
        gt_path = os.path.join(dataset_dir, name + ".json")

        vis, inter = process_one(img_path, gt_path, tag_img, config)
        if vis is not None:
            cv2.imwrite(os.path.join(out_dir, name + ".png"), vis)
            all_intermediates[name] = inter

        if (idx + 1) % 20 == 0 or idx == len(samples) - 1:
            print(f"  [{idx+1}/{len(samples)}] visualized")

    # 保存全部中间量 JSON
    with open(os.path.join(out_dir, "intermediates.json"), "w") as f:
        json.dump(all_intermediates, f, indent=2)

    print(f"\n  Output dir : {out_dir}/")
    print(f"  Images     : {len(all_intermediates)} annotated PNGs")
    print(f"  Data       : intermediates.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AprilTag 可视化")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--dataset", default=None, help="数据集目录")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--max-images", type=int, default=None, help="最多处理图片数")
    args = parser.parse_args()

    config = get_config(args.config)
    print("=" * 60)
    print("  VISUALIZE - Detection Intermediate Output")
    print("=" * 60)
    run(args.dataset, args.output_dir, args.max_images, config)
