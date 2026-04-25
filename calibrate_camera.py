"""
棋盘格相机标定脚本
==================
从一组棋盘格照片标定出 CameraProfile，保存为 JSON 文件。

用法:
    python calibrate_camera.py --images data/calib/*.jpg --pattern 9x6 --square 0.025

输出:
    camera_profiles/<name>.json   # 可被 detect_and_measure.py 加载

依赖:
    opencv-python, numpy, camera_profile (项目内)
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

from camera_profile import CameraProfile


def _parse_pattern(s: str):
    """解析 '9x6' → (9, 6)"""
    parts = s.strip().lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"棋盘格规格格式错误：'{s}'，应为 行数x列数，例：9x6")
    return int(parts[0]), int(parts[1])


def _list_images(pattern: str) -> list[str]:
    """展开 glob 模式，支持目录"""
    paths = sorted(glob.glob(pattern))
    if not paths:
        paths = sorted(glob.glob(os.path.join(pattern, "*")))
    return paths


def _draw_corners(img, corners, pattern):
    """在图上画出检测到的角点，用于调试"""
    return cv2.drawChessboardCorners(img.copy(), pattern, corners, True)


def calibrate_checkerboard(
    image_paths: list[str],
    pattern: tuple[int, int],
    square_size_m: float,
    fix_aspect: bool = True,
    zero_tangent: bool = True,
    rational: bool = False,
    verbose: bool = True,
) -> CameraProfile:
    """从棋盘格图像标定相机内参。

    Args:
        image_paths: 棋盘格图像路径列表
        pattern: 内角点数目 (rows, cols)，如 (9, 6)
        square_size_m: 棋盘格方格边长（米）
        fix_aspect: 固定 fx/fy 比率
        zero_tangent: 假设切向畸变 p1=p2=0
        rational: 启用有理畸变模型（k4-k6）
        verbose: 打印进度

    Returns:
        CameraProfile

    Raises:
        ValueError: 有效图像不足
    """
    rows, cols = pattern
    # 世界坐标：棋盘格平面上角点的 3D 位置（Z=0）
    obj_point = np.zeros((rows * cols, 3), dtype=np.float32)
    obj_point[:, :2] = np.mgrid[0:rows, 0:cols].T.reshape(-1, 2) * square_size_m

    # 亚像素角点精化参数
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    obj_points = []   # 3D 点（世界坐标）
    img_points = []   # 2D 点（像素坐标）
    good_images = []
    failed_images = []
    h, w = 0, 0       # 从第一张成功的图片获取尺寸

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            failed_images.append((path, "无法读取"))
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (rows, cols), None)

        if not found:
            failed_images.append((path, "未检测到角点"))
            continue

        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(obj_point)
        img_points.append(corners_sub)
        good_images.append(path)

        if h == 0:
            h, w = gray.shape

    n_good = len(good_images)
    if n_good < 3:
        raise ValueError(
            f"有效图像不足（{n_good}/3），无法标定。"
            f"请检查棋盘格规格 ({rows}x{cols}) 与拍摄角度。"
        )

    if verbose:
        print(f"  有效图像: {n_good}/{len(image_paths)}")
        for p in failed_images:
            print(f"  [跳过] {os.path.basename(p[0])}: {p[1]}")

    # 标定标志
    flags = 0
    if fix_aspect:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    if zero_tangent:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST
    if rational:
        flags |= cv2.CALIB_RATIONAL_MODEL

    ret, K, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None, flags=flags
    )

    rms = float(ret)
    dist_list = dist_coeffs.flatten().tolist() if dist_coeffs is not None else []

    if verbose:
        print(f"  重投影误差: {rms:.4f} px")
        print(f"  K = {K.tolist()}")
        print(f"  dist_coeffs = {dist_list}")

    return CameraProfile(
        name=os.path.splitext(os.path.basename(image_paths[0]))[0]
        if image_paths else "camera",
        image_width=w,
        image_height=h,
        K=K,
        dist_coeffs=dist_list,
        reprojection_error_px=rms,
        calibration_target={
            "type": "checkerboard",
            "pattern": list(pattern),
            "square_size_m": square_size_m,
        },
    )


def _build_parser():
    parser = argparse.ArgumentParser(
        description="棋盘格相机标定"
    )
    parser.add_argument("--images", required=True,
                        help="棋盘格图片路径（glob 或目录）")
    parser.add_argument("--pattern", default="9x6",
                        help='内角点行列数，如 "9x6" (默认: 9x6)')
    parser.add_argument("--square", type=float, default=0.025,
                        help="棋盘格方格边长，单位米 (默认: 0.025)")
    parser.add_argument("--output", default=None,
                        help="输出路径 (默认: camera_profiles/<name>.json)")
    parser.add_argument("--no-fix-aspect", action="store_true",
                        help="不固定 fx/fy 比率")
    parser.add_argument("--no-zero-tangent", action="store_true",
                        help="不假设切向畸变为零")
    parser.add_argument("--rational", action="store_true",
                        help="启用有理畸变模型 (k4-k6)")
    parser.add_argument("--debug-dir", default=None,
                        help="保存角点标注图到此目录（可选）")
    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    image_paths = _list_images(args.images)
    if not image_paths:
        print(f"[ERROR] 未找到图片: {args.images}")
        sys.exit(1)

    pattern = _parse_pattern(args.pattern)
    square_size_m = args.square

    print("=" * 60)
    print("  相机标定")
    print(f"  图片     : {len(image_paths)} 张")
    print(f"  棋盘格   : {pattern[0]}x{pattern[1]} 内角点")
    print(f"  方格尺寸 : {square_size_m*1000:.1f} mm")
    print("=" * 60)

    profile = calibrate_checkerboard(
        image_paths,
        pattern,
        square_size_m,
        fix_aspect=not args.no_fix_aspect,
        zero_tangent=not args.no_zero_tangent,
        rational=args.rational,
        verbose=True,
    )

    # 保存角点标注图（可选）
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
        rows, cols = pattern
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (rows, cols), None)
            if found:
                vis = _draw_corners(img, corners, (rows, cols))
                out_path = os.path.join(args.debug_dir, os.path.basename(path))
                cv2.imwrite(out_path, vis)
        print(f"  角点标注图已保存至: {args.debug_dir}/")

    # 确定输出路径
    out_path = args.output
    if out_path is None:
        os.makedirs("camera_profiles", exist_ok=True)
        out_path = f"camera_profiles/{profile.name}.json"
        # 防止覆盖：如果默认路径已存在，加 _1, _2 后缀
        if os.path.exists(out_path):
            base, ext = os.path.splitext(out_path)
            i = 1
            while os.path.exists(f"{base}_{i}{ext}"):
                i += 1
            out_path = f"{base}_{i}{ext}"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    profile.save(out_path)
    print(f"  标定结果已保存: {out_path}")
    print(f"  使用方式: 在 pipeline_config.json 中设置")
    print(f'    "camera_profile": "{out_path}"')


if __name__ == "__main__":
    main()
