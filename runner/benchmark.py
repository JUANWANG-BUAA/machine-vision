"""Runtime benchmark workflow."""

from __future__ import annotations

import os
import statistics
import time

import cv2

from release import AprilTagEstimator

from .common import collect_images, load_release_config, percentile, write_json


def run_benchmark(settings):
    images = collect_images(settings.image_patterns)
    frames = [cv2.imread(path) for path in images]
    frames = [frame for frame in frames if frame is not None]
    if not frames:
        raise SystemExit(f"no readable images: {settings.image_patterns}")

    estimator = AprilTagEstimator(load_release_config(settings))
    for frame in frames[:settings.benchmark_warmup]:
        estimator.process_frame(frame, roi=settings.roi)

    times = []
    detected = 0
    for idx in range(settings.benchmark_frames):
        frame = frames[idx % len(frames)]
        start = time.perf_counter()
        result = estimator.process_frame(frame, roi=settings.roi)
        times.append((time.perf_counter() - start) * 1000.0)
        detected += int(result.detected)

    mean_ms = statistics.mean(times)
    summary = {
        "frames": len(times),
        "detected": detected,
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms,
        "p90_ms": percentile(times, 90),
        "p99_ms": percentile(times, 99),
    }
    write_json(os.path.join(settings.output_dir, "benchmark.json"), summary)
    print(
        f"frames={summary['frames']} detected={detected}/{len(times)} "
        f"mean={mean_ms:.3f}ms fps={summary['fps']:.1f} "
        f"p90/p99={summary['p90_ms']:.3f}/{summary['p99_ms']:.3f}ms"
    )
