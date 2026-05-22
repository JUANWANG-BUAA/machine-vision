"""release 包的命令行演示入口。

真实集成建议直接使用 AprilTagEstimator.process_frame(frame_bgr)，CLI 主要用于
快速验证配置、图片和输出 JSON。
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
    parser = argparse.ArgumentParser(description="AprilTag release SDK demo CLI.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--config", default=None, help="Release config JSON path.")
    parser.add_argument("--output", default=None, help="Optional output JSON path.")
    parser.add_argument("--roi", default=None, help="检测 ROI，格式 x,y,w,h。")
    parser.add_argument("--debug-image", default=None, help="保存带检测结果标注的调试图。")
    parser.add_argument("--json", action="store_true", help="Print full JSON result.")
    parser.add_argument("--compact", action="store_true", help="Use compact JSON.")
    return parser


def _parse_roi(value):
    if not value:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise SystemExit("--roi 格式应为 x,y,w,h")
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
            print(
                f"tag[{idx}] id={tag.tag_id} "
                f"distance={pose.distance_m:.4f}m "
                f"depth={pose.depth_m:.4f}m "
                f"tvec={pose.tvec} "
                f"reproj={pose.reprojection_error_px:.3f}px"
            )
        else:
            print(f"tag[{idx}] id={tag.tag_id} pose failed: {pose.error}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"[ERROR] cannot read image: {args.image}", file=sys.stderr)
        return 2

    config = load_config(args.config)
    estimator = AprilTagEstimator(config)
    result = estimator.process_frame(frame, roi=_parse_roi(args.roi))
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

    return 0 if result.detected else 2


if __name__ == "__main__":
    raise SystemExit(main())
