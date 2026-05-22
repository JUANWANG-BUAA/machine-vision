"""release SDK 实时性基准测试。

用已有图片循环模拟视频流，不依赖真实摄像头。测试目标是证明 release SDK
在外部视频流调用方式下的单帧耗时和 FPS，并对比全图/ROI/绘制等模式。
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
import time

import cv2

from release import AprilTagEstimator, draw_result, load_config


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def collect_images(path: str):
    if os.path.isdir(path):
        images = []
        for ext in IMAGE_EXTS:
            images.extend(glob.glob(os.path.join(path, f"*{ext}")))
        return sorted(images)
    return sorted(glob.glob(path))


def parse_roi(value):
    if not value:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise SystemExit("--roi 格式应为 x,y,w,h")
    return tuple(int(float(part)) for part in parts)


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def summarize(name, frame_times_ms, detect_times_ms, pnp_times_ms, detected_count):
    total = len(frame_times_ms)
    mean_ms = statistics.mean(frame_times_ms) if frame_times_ms else 0.0
    median_ms = statistics.median(frame_times_ms) if frame_times_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 1e-9 else 0.0
    print("\n" + "=" * 72)
    print(f"  {name}")
    print("=" * 72)
    print(f"  frames:       {total}")
    print(f"  detected:     {detected_count}/{total}")
    print(f"  mean:         {mean_ms:.3f} ms/frame  ({fps:.1f} FPS)")
    print(f"  median:       {median_ms:.3f} ms/frame")
    print(f"  p90 / p99:    {percentile(frame_times_ms, 90):.3f} / {percentile(frame_times_ms, 99):.3f} ms")
    print(f"  min / max:    {min(frame_times_ms):.3f} / {max(frame_times_ms):.3f} ms")
    if detect_times_ms:
        print(f"  detect mean:  {statistics.mean(detect_times_ms):.3f} ms")
    if pnp_times_ms:
        print(f"  pnp mean:     {statistics.mean(pnp_times_ms):.3f} ms")


def run_benchmark(args):
    images = collect_images(args.images)
    if not images:
        raise SystemExit(f"[ERROR] 没有找到图片: {args.images}")

    if args.limit_images > 0:
        images = images[:args.limit_images]

    frames = []
    for path in images:
        frame = cv2.imread(path)
        if frame is None:
            continue
        frames.append((path, frame))
    if not frames:
        raise SystemExit("[ERROR] 没有可读取的图片")

    config = load_config(args.config)
    estimator = AprilTagEstimator(config)
    roi = parse_roi(args.roi)

    # warmup 不计入统计，避免首次 OpenCV 初始化影响结果。
    for idx in range(min(args.warmup, len(frames))):
        estimator.process_frame(frames[idx][1], roi=roi)

    frame_times = []
    detect_times = []
    pnp_times = []
    detected = 0

    total_iters = args.frames
    for idx in range(total_iters):
        _, frame = frames[idx % len(frames)]
        start = time.perf_counter()
        result = estimator.process_frame(frame, roi=roi)
        if args.draw:
            draw_result(frame, result, copy=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        frame_times.append(elapsed_ms)
        timing = result.metadata.get("timing_ms", {})
        if "detect" in timing:
            detect_times.append(float(timing["detect"]))
        if "pnp" in timing:
            pnp_times.append(float(timing["pnp"]))
        if result.detected:
            detected += 1

    mode = "ROI" if roi else "FULL"
    if args.draw:
        mode += " + draw"
    summarize(mode, frame_times, detect_times, pnp_times, detected)


def build_parser():
    parser = argparse.ArgumentParser(description="release SDK 实时性基准测试")
    parser.add_argument("--images", default="data/real_distance", help="图片目录或 glob")
    parser.add_argument("--config", default="release/default_config.json", help="release 配置路径")
    parser.add_argument("--frames", type=int, default=300, help="模拟视频流帧数")
    parser.add_argument("--warmup", type=int, default=10, help="预热帧数")
    parser.add_argument("--limit-images", type=int, default=0, help="最多读取多少张图片，0 表示全部")
    parser.add_argument("--roi", default=None, help="ROI，格式 x,y,w,h")
    parser.add_argument("--draw", action="store_true", help="同时测试 draw_result 绘制开销")
    return parser


if __name__ == "__main__":
    run_benchmark(build_parser().parse_args())
