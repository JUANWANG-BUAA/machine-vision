"""release 包的命令行演示入口。

真实集成建议直接使用 AprilTagEstimator.process_frame(frame_bgr)，CLI 主要用于
快速验证配置、图片和输出 JSON。

退出码约定：0=成功检测到 tag；1=未检测到 tag；2=输入错误（读图失败、
--roi 格式错误等）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

from .config import load_config
from .drawing import draw_result
from .estimator import AprilTagEstimator


def build_parser():
    parser = argparse.ArgumentParser(
        description="AprilTag release SDK 演示命令行。")
    parser.add_argument("--image", required=True, help="输入图片路径。")
    parser.add_argument("--config", default=None,
                        help="release 配置 JSON 路径，默认使用内置配置。")
    parser.add_argument("--output", default=None,
                        help="可选的输出 JSON 路径。")
    parser.add_argument("--roi", default=None, help="检测 ROI，格式 x,y,w,h。")
    parser.add_argument("--debug-image", default=None,
                        help="保存带检测结果标注的调试图。")
    parser.add_argument("--json", action="store_true",
                        help="打印完整 JSON 结果。")
    parser.add_argument("--compact", action="store_true",
                        help="使用紧凑 JSON（无缩进）。")
    return parser


def _parse_roi(value):
    if not value:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi 格式应为 x,y,w,h")
    return tuple(int(float(part)) for part in parts)


def _print_summary(result):
    """打印适合人眼快速查看的摘要。"""
    print(f"detected: {result.detected}")
    if not result.detected:
        print(f"error: {result.error}")
        return
    for idx, tag in enumerate(result.tags):
        pose = tag.pose
        if pose.ok:
            distance = pose.effective_distance_m
            depth = pose.effective_depth_m
            dist_s = "NA" if distance is None else f"{distance:.4f}m"
            depth_s = "NA" if depth is None else f"{depth:.4f}m"
            print(
                f"tag[{idx}] id={tag.tag_id} "
                f"distance={dist_s} "
                f"depth={depth_s} "
                f"tvec={pose.tvec} "
                f"reproj={pose.reprojection_error_px:.3f}px"
            )
        else:
            print(f"tag[{idx}] id={tag.tag_id} pose failed: {pose.error}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"[ERROR] 无法读取图片: {args.image}", file=sys.stderr)
        return 2

    try:
        roi = _parse_roi(args.roi)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    config = load_config(args.config)
    estimator = AprilTagEstimator(config)
    result = estimator.process_frame(frame, roi=roi)
    data = result.to_dict()

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=None if args.compact else 2, ensure_ascii=False)

    if args.debug_image:
        debug = draw_result(frame, result, copy=True)
        cv2.imwrite(args.debug_image, debug)

    if args.json:
        print(json.dumps(data, indent=None if args.compact else 2, ensure_ascii=False))
    else:
        _print_summary(result)

    return 0 if result.detected else 1


if __name__ == "__main__":
    raise SystemExit(main())
