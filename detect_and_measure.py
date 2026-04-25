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


def create_detector(config=None):
    """创建ArUco检测器

    Args:
        config: 配置对象，None则使用默认配置
    Returns:
        ArUcoDetector实例
    """
    if config is None:
        config = get_config()

    tag_cfg = config.tag
    dictionary = cv2.aruco.getPredefinedDictionary(tag_cfg.family)
    detector_params = cv2.aruco.DetectorParameters()
    return cv2.aruco.ArucoDetector(dictionary, detector_params)


def preprocess_image(image, method="bilateral"):
    """图像预处理：滤波去噪，提升角点检测精度

    Args:
        image: BGR图像
        method: 滤波方法
            - "bilateral": 双边滤波（推荐，去噪+保留边缘）
            - "gaussian": 高斯滤波（快速，但模糊边缘）
            - "median": 中值滤波（去椒盐噪声）
            - "none": 不滤波
    Returns:
        滤波后的图像
    """
    if method == "none":
        return image
    elif method == "bilateral":
        return cv2.bilateralFilter(image, 9, 75, 75)
    elif method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    elif method == "median":
        return cv2.medianBlur(image, 5)
    else:
        return image


def detect_tag(image, detector=None, config=None):
    """检测AprilTag，返回角点和ID

    Args:
        image: BGR图像
        detector: ArUco检测器实例（可选，避免重复创建）
        config: 配置对象
    Returns:
        corners, ids
    """
    if config is None:
        config = get_config()

    if detector is None:
        detector = create_detector(config)

    # 预处理
    preprocess_method = config.detection.preprocess
    filtered = preprocess_image(image, method=preprocess_method)

    # 检测
    corners, ids, rejected = detector.detectMarkers(
        cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY))
    return corners, ids


def compute_reprojection_error(corners, rvec, tvec, K, tag_size, dist_coeffs=None):
    """计算PnP重投影误差

    Args:
        corners: 检测到的角点
        rvec: 旋转向量
        tvec: 平移向量
        K: 相机内参
        tag_size: 标签尺寸
        dist_coeffs: 畸变系数列表或 None
    Returns:
        mean_error: 平均重投影误差（像素）
        projected_corners: 投影后的角点
    """
    obj_points = np.array([
        [-tag_size/2,  tag_size/2, 0],
        [ tag_size/2,  tag_size/2, 0],
        [ tag_size/2, -tag_size/2, 0],
        [-tag_size/2, -tag_size/2, 0]
    ], dtype=np.float64)

    dc = np.array(dist_coeffs, dtype=np.float64) if dist_coeffs else None
    projected, _ = cv2.projectPoints(
        obj_points, rvec, tvec, K, dc)
    projected = projected.reshape(-1, 2)

    detected = corners[0].reshape(4, 2)
    error = np.linalg.norm(detected - projected, axis=1)
    mean_error = float(np.mean(error))

    return mean_error, projected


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
    dc = np.array(dist_coeffs, dtype=np.float64) if dist_coeffs else None

    obj_points = np.array([
        [-tag_size/2,  tag_size/2, 0],
        [ tag_size/2,  tag_size/2, 0],
        [ tag_size/2, -tag_size/2, 0],
        [-tag_size/2, -tag_size/2, 0]
    ], dtype=np.float64)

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

    # 加载 camera profile（如有），替换内参 K 和畸变系数
    dist_coeffs = None
    if config.camera_profile:
        from camera_profile import CameraProfile
        profile = CameraProfile.load(config.camera_profile)
        h, w = img.shape[:2]
        K = profile.get_scaled_K(w, h)
        dist_coeffs = profile.dist_coeffs
    else:
        K = config.camera.K

    tag_size = config.tag.size
    detector = create_detector(config)

    corners, ids = detect_tag(img, detector=detector, config=config)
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
    for method_name in enabled_methods:
        if method_name not in METHODS:
            continue
        method_info = METHODS[method_name]
        mr = method_info["fn"](corners, K, tag_size, dist_coeffs=dist_coeffs)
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
    for idx, name in enumerate(samples):
        # 尝试常见扩展名
        img_path = os.path.join(dataset_dir, name + ".png")
        if not os.path.exists(img_path):
            for ext in (".jpg", ".jpeg", ".bmp", ".tiff"):
                img_path = os.path.join(dataset_dir, name + ext)
                if os.path.exists(img_path):
                    break
        if verbose:
            print(f"\n  [{idx+1}/{len(samples)}] {name}")
        res = process_image(img_path, config=config, verbose=verbose)
        if res is not None:
            results[name] = res

    n_det = sum(1 for r in results.values() if r.get("detected"))
    print(f"\n{sep}")
    print(f"  Done: {n_det}/{len(samples)} detected, "
          f"{len(results)-n_det} failed")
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
    args = parser.parse_args()

    # 加载配置
    config = get_config(args.config)

    # 命令行参数覆盖
    if args.preprocess is not None:
        config._raw["detection"]["preprocess"] = args.preprocess
    if args.refine is not None:
        config._raw["detection"]["refine_corners"] = args.refine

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
