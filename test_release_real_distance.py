"""外部调用 release 包评估真实距离数据集。

这个文件故意放在 release/ 目录外，模拟小车系统或其他外部程序如何调用
release SDK。它不使用实验管线里的 eval_real_distance.py，只依赖:

    from release import AprilTagEstimator, load_config

默认数据集文件名格式:
    d050_001.jpg -> 0.50m
    d1.20m_001.jpg -> 1.20m
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import statistics
from collections import defaultdict

import cv2

from release import AprilTagEstimator, load_config


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_distance_from_name(path: str):
    """从文件名解析真值距离。

    支持:
        d050_001.jpg   -> 0.50m
        d050cm_001.jpg -> 0.50m
        d1.20m_001.jpg -> 1.20m
        d300mm_001.jpg -> 0.30m
    """
    name = os.path.splitext(os.path.basename(path))[0]
    match = re.search(
        r"(?:^|[_-])d(?P<value>\d+(?:\.\d+)?)(?P<unit>m|cm|mm)?(?:$|[_-])",
        name,
        re.IGNORECASE,
    )
    if not match:
        return None

    value_text = match.group("value")
    value = float(value_text)
    unit = (match.group("unit") or "").lower()

    if unit == "m":
        return value
    if unit == "cm":
        return value / 100.0
    if unit == "mm":
        return value / 1000.0

    # 无单位时：带小数按米，整数按厘米。
    return value if "." in value_text else value / 100.0


def collect_images(path: str):
    """收集目录或 glob 下的图片路径。"""
    if os.path.isdir(path):
        images = []
        for ext in IMAGE_EXTS:
            images.extend(glob.glob(os.path.join(path, f"*{ext}")))
        return sorted(images)
    return sorted(glob.glob(path))


def limit_per_distance(images, max_per_distance: int):
    if max_per_distance <= 0:
        return images

    groups = defaultdict(list)
    for image_path in images:
        true_m = parse_distance_from_name(image_path)
        if true_m is not None:
            groups[true_m].append(image_path)

    limited = []
    for true_m in sorted(groups):
        limited.extend(sorted(groups[true_m])[:max_per_distance])
    return limited


def evaluate(args):
    config = load_config(args.config)
    estimator = AprilTagEstimator(config)

    images = collect_images(args.images)
    images = limit_per_distance(images, args.max_per_distance)
    if not images:
        raise SystemExit(f"[ERROR] 没有找到图片: {args.images}")

    rows = []
    skipped = []

    for image_path in images:
        true_m = parse_distance_from_name(image_path)
        if true_m is None:
            skipped.append((image_path, "无法从文件名解析真值距离"))
            continue

        frame = cv2.imread(image_path)
        if frame is None:
            skipped.append((image_path, "无法读取图片"))
            continue

        result = estimator.process_frame(frame)
        if not result.detected:
            rows.append({
                "image": image_path,
                "true_m": true_m,
                "detected": False,
                "measured_m": None,
                "error_m": None,
                "error_mm": None,
                "error_pct": None,
                "reason": result.error,
            })
            continue

        tag = result.tags[0]
        pose = tag.pose
        raw_measured = pose.depth_m if args.metric == "depth" else pose.distance_m
        corrected = (
            pose.depth_corrected_m if args.metric == "depth"
            else pose.distance_corrected_m
        )
        measured = corrected if args.use_corrected and corrected is not None else raw_measured
        error_m = measured - true_m
        rows.append({
            "image": image_path,
            "true_m": true_m,
            "detected": True,
            "tag_id": tag.tag_id,
            "measured_m": measured,
            "raw_m": raw_measured,
            "corrected_m": corrected,
            "distance_m": pose.distance_m,
            "depth_m": pose.depth_m,
            "error_m": error_m,
            "error_mm": error_m * 1000.0,
            "abs_error_mm": abs(error_m) * 1000.0,
            "error_pct": abs(error_m) / true_m * 100.0,
            "reprojection_error_px": pose.reprojection_error_px,
        })

    print_report(rows, skipped, args.metric)


def print_report(rows, skipped, metric: str):
    detected = [r for r in rows if r.get("detected") and r.get("measured_m") is not None]
    failed = [r for r in rows if not r.get("detected")]

    print("\n" + "=" * 86)
    print("  release SDK 真实距离数据集评估")
    print(f"  metric: {metric} ({'tvec[2] 前向深度' if metric == 'depth' else '欧几里得距离'})")
    print("=" * 86)

    print(
        f"  {'image':<24s} {'true/m':>8s} {'raw/m':>8s} {'meas/m':>8s} "
        f"{'err/mm':>9s} {'abs/mm':>9s} {'err/%':>8s} {'reproj':>8s}"
    )
    print("  " + "-" * 84)

    for row in rows:
        image_name = os.path.basename(row["image"])
        if not row.get("detected"):
            print(
                f"  {image_name:<24s} {row['true_m']:>8.3f} "
                f"{'FAILED':>8s} {'FAILED':>8s} {'-':>9s} {'-':>9s} {'-':>8s} {'-':>8s}"
            )
            continue
        print(
            f"  {image_name:<24s} {row['true_m']:>8.3f} "
            f"{row['raw_m']:>8.4f} {row['measured_m']:>8.4f} {row['error_mm']:>9.1f} "
            f"{row['abs_error_mm']:>9.1f} {row['error_pct']:>7.2f}% "
            f"{row['reprojection_error_px']:>8.3f}"
        )

    print("  " + "-" * 84)
    total = len(rows)
    n_ok = len(detected)
    print(f"  检测成功: {n_ok}/{total}")

    if detected:
        abs_errs = [r["abs_error_mm"] for r in detected]
        signed_errs = [r["error_mm"] for r in detected]
        rmse = math.sqrt(statistics.mean([e * e for e in signed_errs]))
        print(f"  Mean abs error: {statistics.mean(abs_errs):.2f} mm")
        print(f"  Median abs err: {statistics.median(abs_errs):.2f} mm")
        print(f"  RMSE:           {rmse:.2f} mm")
        print(f"  Max abs error:  {max(abs_errs):.2f} mm")

    if failed:
        print("\n  检测失败:")
        for row in failed:
            print(f"    {os.path.basename(row['image'])}: {row.get('reason')}")

    if skipped:
        print("\n  跳过:")
        for image_path, reason in skipped:
            print(f"    {os.path.basename(image_path)}: {reason}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="外部调用 release SDK，对真实距离图片数据集做误差评估。"
    )
    parser.add_argument(
        "--images",
        default="data/real_distance",
        help="图片目录或 glob，默认 data/real_distance",
    )
    parser.add_argument(
        "--config",
        default="release/default_config.json",
        help="release 配置文件路径",
    )
    parser.add_argument(
        "--metric",
        choices=["depth", "distance"],
        default="depth",
        help="用 depth_m(tvec[2]) 或 distance_m 计算误差，默认 depth",
    )
    parser.add_argument(
        "--max-per-distance",
        type=int,
        default=0,
        help="每个距离档最多评估 N 张，0 表示全部",
    )
    parser.add_argument(
        "--use-corrected",
        action="store_true",
        help="如果 release 配置启用了校正，并且结果包含 corrected 字段，则用 corrected 计算误差",
    )
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
