"""Benchmark release detection on image frames."""

import _context  # noqa: F401

from runner import RunSettings, run


IMAGE_PATTERNS = ["data/real_distance/*.jpg"]
OUTPUT_DIR = "data/results/examples/benchmark"
FRAMES = 300
WARMUP = 10


if __name__ == "__main__":
    run(RunSettings(
        task="benchmark",
        image_patterns=IMAGE_PATTERNS,
        output_dir=OUTPUT_DIR,
        benchmark_frames=FRAMES,
        benchmark_warmup=WARMUP,
        config_overrides={
            "tag": {"target_ids": None},
            "selection": {"max_tags": None},
        },
    ))
