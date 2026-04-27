"""
AprilTag检测与测距模块
=====================
支持从配置文件加载参数，可自由配置检测和算法参数。

用法:
    python detect_and_measure.py                          # 使用默认配置
    python detect_and_measure.py --config my_config.json  # 使用自定义配置
"""

import cv2
import numpy as np
import json
import os
import argparse
from config import get_config
from measure import METHODS
from vision.detector import create_detector, detect_tag, preprocess_image
from vision.geometry import dist_coeffs_array, tag_object_points
from vision.pnp import compute_reprojection_error

CORNER_REFINE_BLEND = 0.5  # blend factor for projection-corner refinement iteration


def refine_with_reprojection(corners, K, tag_size, dist_coeffs=None, config=None):
    """用重投影迭代优化角点

    Args:
        corners: 原始检测角点
        K: 相机内参
        tag_size: 标签尺寸
        dist_coeffs: 畸变系数列表或 None
        config: 配置对象
    Returns:
        refined_corners: 优化后的角点
        rvec, tvec: 最终位姿
        reprojection_error: 最终重投影误差
    """
    if config is None:
        config = get_config()

    max_iterations = config.detection.max_refine_iterations
    threshold = config.detection.refine_threshold
    dc = dist_coeffs_array(dist_coeffs)
    obj_points = tag_object_points(tag_size)

    current_corners = corners[0].reshape(4, 2).astype(np.float64)

    for i in range(max_iterations):
        success, rvec, tvec = cv2.solvePnP(
            obj_points, current_corners, K, dc,
            flags=cv2.SOLVEPNP_ITERATIVE)

        if not success:
            return corners, None, None, float('inf')

        projected, _ = cv2.projectPoints(
            obj_points, rvec, tvec, K, dc)
        projected = projected.reshape(-1, 2)

        error = np.linalg.norm(current_corners - projected, axis=1)
        mean_error = float(np.mean(error))

        if mean_error < threshold:
            break

        current_corners = CORNER_REFINE_BLEND * projected + (1.0 - CORNER_REFINE_BLEND) * current_corners

    refined_corners = [current_corners.reshape(1, 4, 2)]
    return refined_corners, rvec, tvec, mean_error


# ── 核心管线 ──────────────────────────────────────────────

def process_image(image_path, config=None, verbose=False):
    """Process single image — detect all tags and run all enabled algorithms per tag.

    Returns:
        {"tags": [{"tag_id": int, "corners": [...], "distance_xxx": ..., ...}, ...]}
        Empty tags array means no tag detected.
    """
    if config is None:
        config = get_config()

    img = cv2.imread(image_path)
    if img is None:
        return None

    # Camera profile / undistortion
    dist_coeffs = None
    if config.camera_profile:
        from vision.camera import CameraSession
        session = CameraSession.from_profile(config.camera_profile)
        img, K, _ = session.prepare(img, raw_detect=False)
    else:
        K = config.camera.K

    tag_size = config.tag.size
    detector = create_detector(config)

    # Reset ROI trackers: batch images are independent — always full-frame
    from vision.detector import _roi_tracker, _multi_roi_tracker
    _roi_tracker.reset()
    _multi_roi_tracker.reset()
    _multi_roi_tracker.force_full_frame()

    corners, ids = detect_tag(img, detector=detector, config=config)
    if ids is None or len(ids) == 0:
        if verbose:
            print("    [FAIL] No AprilTag detected")
        return {"tags": []}

    enabled_methods = config.algorithms.get_enabled()
    tags = []

    for i in range(len(ids)):
        tag_corners = [corners[i]]  # single-element list for algorithm interface
        tag_id = int(ids[i][0])

        tag_result = {"tag_id": tag_id,
                      "corners": corners[i].reshape(4, 2).tolist()}

        # Optional: corner refinement per tag
        if config.detection.refine_corners:
            refined_corners, rvec_refined, tvec_refined, repr_error = \
                refine_with_reprojection(tag_corners, K, tag_size,
                                         dist_coeffs=dist_coeffs, config=config)
            tag_result["reprojection_error"] = repr_error
            if rvec_refined is not None:
                tag_result["rvec_refined"] = rvec_refined.flatten().tolist()
                tag_result["tvec_refined"] = tvec_refined.flatten().tolist()
                tag_result["distance_refined"] = float(np.linalg.norm(tvec_refined))
            tag_corners = refined_corners

        # Run all enabled algorithms for this tag
        for method_name in enabled_methods:
            if method_name not in METHODS:
                continue
            method_info = METHODS[method_name]
            mr = method_info["fn"](tag_corners, K, tag_size, dist_coeffs=dist_coeffs)
            tag_result[f"distance_{method_name}"] = mr["distance_m"]
            if mr.get("rvec") is not None:
                tag_result[f"rvec_{method_name}"] = mr["rvec"]
            if mr.get("tvec") is not None:
                tag_result[f"tvec_{method_name}"] = mr["tvec"]
            # Pass through extra keys from algorithm return
            for extra_key in ("edge_lens", "avg_edge_px", "reproj_err",
                              "quat", "candidates", "held",
                              "jump_rot_deg", "jump_trans_m"):
                if extra_key in mr:
                    tag_result[extra_key] = mr[extra_key]

        tags.append(tag_result)

    if verbose:
        c0 = corners[0].reshape(4, 2)
        labels = ["TL", "TR", "BR", "BL"]
        for ti, tag_result in enumerate(tags):
            tid = tag_result["tag_id"]
            corners_2d = tag_result["corners"]
            print(f"    Tag ID   : {tid}"
                  + (f"  ({ti+1}/{len(tags)})" if len(tags) > 1 else ""))
            print(f"    Corners  : " + "  ".join(
                f"{l}=({corners_2d[i][0]:.1f},{corners_2d[i][1]:.1f})"
                for i, l in enumerate(labels)))
            if "reprojection_error" in tag_result:
                print(f"    Reproj err: {tag_result['reprojection_error']:.2f} px")
            for method_name in enabled_methods:
                dist = tag_result.get(f"distance_{method_name}")
                tag = f"    [{method_name:>12s}]"
                if dist is not None:
                    print(f"{tag} dist = {dist:.4f} m")
                else:
                    print(f"{tag} FAILED")
            if ti < len(tags) - 1:
                print()

    return {"tags": tags}


def process_dataset(dataset_dir=None, out_path=None, config=None, verbose=True):
    """处理整个数据集

    Args:
        dataset_dir: 数据集目录
        out_path: 输出结果路径
        config: 配置对象
        verbose: 是否打印详细信息
    """
    if config is None:
        config = get_config()

    if dataset_dir is None:
        dataset_dir = config.pipeline.input_dir
    if out_path is None:
        out_path = os.path.join(config.pipeline.output_dir, "results.json")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # 真实相机模式：扫描图片文件；仿真模式：从 sample_list.json 读取
    is_real = bool(config.camera_profile)
    if is_real:
        import glob
        extensions = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff")
        samples_set = set()
        for ext in extensions:
            for path in glob.glob(os.path.join(dataset_dir, ext)):
                samples_set.add(os.path.splitext(os.path.basename(path))[0])
        samples = sorted(samples_set)
        mode_label = "REAL CAMERA"
    else:
        with open(os.path.join(dataset_dir, "sample_list.json"), "r") as f:
            samples = json.load(f)
        mode_label = "SYNTHETIC"

    sep = "=" * 64
    K = config.camera.K  # 仅在 title 输出使用，process_image 内部会按模式重新获取
    tag_size = config.tag.size
    method_names = config.algorithms.get_enabled()

    print(f"\n{sep}")
    print(f"  DETECT & MEASURE  [{mode_label}]")
    print(f"  Dataset : {dataset_dir}  ({len(samples)} images)")
    print(f"  K       : fx={K[0,0]:.0f} fy={K[1,1]:.0f} "
          f"cx={K[0,2]:.0f} cy={K[1,2]:.0f}")
    print(f"  Tag size: {tag_size} m")
    print(f"  Methods : {', '.join(method_names)}")
    print(f"  Preprocess: {config.detection.preprocess}")
    print(f"  Refine  : {config.detection.refine_corners}")
    print(sep)

    results = {}
    skipped = []
    for idx, name in enumerate(samples):
        # 尝试常见扩展名
        img_path = os.path.join(dataset_dir, name + ".png")
        if not os.path.exists(img_path):
            for ext in (".jpg", ".jpeg", ".bmp", ".tiff"):
                img_path = os.path.join(dataset_dir, name + ext)
                if os.path.exists(img_path):
                    break
        if not os.path.exists(img_path):
            skipped.append(name)
            continue
        if verbose:
            print(f"\n  [{idx+1}/{len(samples)}] {name}")
        res = process_image(img_path, config=config, verbose=verbose)
        if res is not None:
            results[name] = res

    n_det = sum(1 for r in results.values() if len(r.get("tags", [])) > 0)
    n_tags_total = sum(len(r["tags"]) for r in results.values())
    print(f"\n{sep}")
    print(f"  Done: {n_det}/{len(samples)} images detected, "
          f"{len(results)-n_det} failed, {n_tags_total} tags total")
    if skipped:
        print(f"  Skipped: {len(skipped)} (file not found)")
        for s in skipped[:5]:
            print(f"    {s}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped)-5} more")
    print(f"  Saved: {out_path}")
    print(sep)

    class _JsonEncoder(json.JSONEncoder):
        def default(self, o):
            import numpy as np
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, cls=_JsonEncoder)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AprilTag检测与测距")
    parser.add_argument("--config", default=None,
                       help="配置文件路径 (默认: pipeline_config.json)")
    parser.add_argument("--dataset", default=None,
                       help="数据集目录 (覆盖配置文件)")
    parser.add_argument("--output", default=None,
                       help="输出结果路径 (覆盖配置文件)")
    parser.add_argument("--preprocess", default=None,
                       choices=["bilateral", "gaussian", "median", "none"],
                       help="图像预处理方法 (覆盖配置文件)")
    parser.add_argument("--refine", action="store_true", default=None,
                       help="用重投影优化角点 (覆盖配置文件)")
    parser.add_argument("--demo", action="store_true",
                       help="处理 dataset 前先跑 data/images/test_000.png 单图 demo")
    args = parser.parse_args()

    # 加载配置
    config = get_config(args.config)

    # 命令行参数覆盖
    if args.preprocess is not None:
        config.set_override("detection.preprocess", args.preprocess)
    if args.refine is not None:
        config.set_override("detection.refine_corners", args.refine)

    # single image demo（仅 --demo 时运行）
    if args.demo:
        test_img = "data/images/test_000.png"
        print(f"\n{'='*64}")
        print(f"  Single image: {test_img}")
        print(f"  Config: {args.config or 'default'}")
        print(f"{'='*64}")
        process_image(test_img, config=config, verbose=True)

    # full dataset
    dataset_dir = args.dataset or config.pipeline.input_dir
    output = args.output or os.path.join(config.pipeline.output_dir, "results.json")
    if os.path.isdir(dataset_dir):
        has_sample_list = os.path.exists(os.path.join(dataset_dir, "sample_list.json"))
        has_profile = bool(config.camera_profile)
        if has_sample_list or has_profile:
            process_dataset(dataset_dir, out_path=output,
                           config=config, verbose=True)
        else:
            print(f"\n[WARN] 目录 {dataset_dir} 既无 sample_list.json 也未设置 camera_profile，跳过")
