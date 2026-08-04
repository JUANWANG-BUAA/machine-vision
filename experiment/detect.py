"""
AprilTag检测与测距模块
=====================
支持从配置文件加载参数，可自由配置检测和算法参数。

用法:
    python -m experiment.detect
    python -m experiment.detect --config my_config.json
"""

import cv2
import numpy as np
import json
import os
import argparse
from experiment.config import get_config
from vision.measure import METHODS
from vision.detector import create_detector, detect
from vision.geometry import dist_coeffs_array, tag_object_points

# Extensions tried when discovering/resolving sample image files.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")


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

        alpha = 0.5
        current_corners = alpha * projected + (1 - alpha) * current_corners

    refined_corners = [current_corners.reshape(1, 4, 2)]
    return refined_corners, rvec, tvec, mean_error


# ── 核心管线 ──────────────────────────────────────────────

def process_image(image_path, config=None, verbose=False):
    """处理单张图像

    Args:
        image_path: 图像路径
        config: 配置对象
        verbose: 是否打印详细信息
    Returns:
        检测结果字典
    """
    if config is None:
        config = get_config()

    img = cv2.imread(image_path)
    if img is None:
        return None

    # 加载 camera profile（如有），去畸变 + 替换内参 K
    dist_coeffs = None
    if config.camera_profile:
        from calib.profile import CameraProfile
        from vision.camera import UndistortCache
        try:
            profile = CameraProfile.load(config.camera_profile)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(
                f"Failed to load camera profile "
                f"'{config.camera_profile}': {e}"
            )
        h, w = img.shape[:2]
        undistorter = UndistortCache(alpha=1.0)
        img, K = undistorter.apply(img, profile.get_scaled_K(w, h), profile.dist_coeffs)
    else:
        K = config.camera.K

    tag_size = config.tag.size
    detector = create_detector(config.detection.type,
                               family=config.tag.family)

    corners, ids, _ = detect(img, detector, name=config.detection.type,
                             preprocess=config.detection.preprocess)
    if ids is None or len(ids) == 0:
        if verbose:
            print("    [FAIL] No AprilTag detected")
        return {"detected": False}

    c = corners[0].reshape(4, 2)
    result = {"detected": True, "tag_id": int(ids[0][0]),
              "corners": c.tolist()}

    # 可选：用重投影优化角点
    if config.detection.refine_corners:
        refined_corners, rvec_refined, tvec_refined, repr_error = \
            refine_with_reprojection(corners, K, tag_size,
                                     dist_coeffs=dist_coeffs, config=config)
        result["reprojection_error"] = repr_error
        if rvec_refined is not None:
            result["rvec_refined"] = rvec_refined.flatten().tolist()
            result["tvec_refined"] = tvec_refined.flatten().tolist()
            result["distance_refined"] = float(np.linalg.norm(tvec_refined))
        corners = refined_corners
        c = corners[0].reshape(4, 2)
        result["corners_refined"] = c.tolist()

    # 遍历所有已注册算法
    enabled_methods = config.algorithms.get_enabled()
    algo_cfgs = config.algorithms.algorithms
    for method_name in enabled_methods:
        if method_name not in METHODS:
            continue
        method_info = METHODS[method_name]
        kwargs = {"dist_coeffs": dist_coeffs}
        # PnP flags 等算法参数从配置显式传入
        flags = algo_cfgs.get(method_name, {}).get("flags")
        if flags is not None:
            kwargs["flags"] = flags
        mr = method_info["fn"](corners, K, tag_size, **kwargs)
        result[f"distance_{method_name}"] = mr["distance_m"]
        if mr.get("rvec") is not None:
            result[f"rvec_{method_name}"] = mr["rvec"]
        if mr.get("tvec") is not None:
            result[f"tvec_{method_name}"] = mr["tvec"]

    if verbose:
        print(f"    Tag ID   : {int(ids[0][0])}")
        labels = ["TL", "TR", "BR", "BL"]
        print(f"    Corners  : " + "  ".join(
            f"{l}=({c[i][0]:.1f},{c[i][1]:.1f})" for i, l in enumerate(labels)))
        if "reprojection_error" in result:
            print(f"    Reproj err: {result['reprojection_error']:.2f} px")
        for method_name in enabled_methods:
            dist = result.get(f"distance_{method_name}")
            tag = f"    [{method_name:>12s}]"
            if dist is not None:
                print(f"{tag} dist = {dist:.4f} m")
            else:
                print(f"{tag} FAILED")

    return result


def _discover_samples(dataset_dir):
    """Discover sample names (basename without extension) in a directory."""
    samples = set()
    for filename in os.listdir(dataset_dir):
        base, ext = os.path.splitext(filename)
        if ext.lower() in IMAGE_EXTENSIONS:
            samples.add(base)
    return sorted(samples)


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
        samples = _discover_samples(dataset_dir)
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
        # 按已知扩展名解析图像路径
        img_path = None
        for ext in IMAGE_EXTENSIONS:
            candidate = os.path.join(dataset_dir, name + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path is None:
            skipped.append(name)
            continue
        if verbose:
            print(f"\n  [{idx+1}/{len(samples)}] {name}")
        res = process_image(img_path, config=config, verbose=verbose)
        if res is not None:
            results[name] = res

    n_det = sum(1 for r in results.values() if r.get("detected"))
    print(f"\n{sep}")
    print(f"  Done: {n_det}/{len(samples)} detected, "
          f"{len(results)-n_det} failed")
    if skipped:
        print(f"  Skipped: {len(skipped)} (file not found)")
        for s in skipped[:5]:
            print(f"    {s}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped)-5} more")
    print(f"  Saved: {out_path}")
    print(sep)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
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
    parser.add_argument("--quiet", action="store_true",
                       help="不打印逐图检测详情")
    args = parser.parse_args()

    # 加载配置
    config = get_config(args.config)

    # 命令行参数覆盖
    if args.preprocess is not None:
        config.override("detection", "preprocess", args.preprocess)
    if args.refine is not None:
        config.override("detection", "refine_corners", args.refine)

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
                           config=config, verbose=not args.quiet)
        else:
            print(f"\n[WARN] 目录 {dataset_dir} 既无 sample_list.json 也未设置 camera_profile，跳过")
