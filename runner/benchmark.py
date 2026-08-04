"""Runtime benchmark workflow."""

from __future__ import annotations

import os
import statistics
import time

import cv2

from release import AprilTagEstimator
from release.config import load_config

from .common import collect_images, percentile, write_json


def time_frames(estimator, frames, roi=None, warmup=10):
    """Time process_frame over an iterable of frames.

    The first `warmup` frames pulled from `frames` are processed untimed;
    every remaining frame is timed. Returns (times_ms, detected_count).
    """
    iterator = iter(frames)
    for _ in range(warmup):
        frame = next(iterator, None)
        if frame is None:
            break
        estimator.process_frame(frame, roi=roi)

    times = []
    detected = 0
    for frame in iterator:
        start = time.perf_counter()
        result = estimator.process_frame(frame, roi=roi)
        times.append((time.perf_counter() - start) * 1000.0)
        detected += int(result.detected)
    return times, detected


def _cycle_frames(paths, total):
    """Yield up to `total` frames, reading lazily and caching for reuse."""
    cache = []
    for idx in range(total):
        if idx < len(paths):
            frame = cv2.imread(paths[idx])
            if frame is None:
                continue
            cache.append(frame)
            yield frame
        elif cache:
            yield cache[idx % len(cache)]
        else:
            return


def run_benchmark(settings):
    images = collect_images(settings.image_patterns)
    if not images:
        raise SystemExit(f"no readable images: {settings.image_patterns}")

    estimator = AprilTagEstimator(load_config(settings.config_path, settings.config_overrides))
    frames = _cycle_frames(images, settings.benchmark_warmup + settings.benchmark_frames)
    times, detected = time_frames(
        estimator, frames, roi=settings.roi, warmup=settings.benchmark_warmup)
    if not times:
        raise SystemExit(f"no readable images: {settings.image_patterns}")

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
