"""Run release detection on one image."""

import _context  # noqa: F401

from runner import RunSettings, run


IMAGE_PATH = "data/real_distance/d050_001.jpg"
OUTPUT_DIR = "data/results/examples/single_image"


if __name__ == "__main__":
    run(RunSettings(
        task="image",
        image_path=IMAGE_PATH,
        output_dir=OUTPUT_DIR,
        config_overrides={
            "tag": {"target_ids": None},
            "selection": {"max_tags": None},
        },
    ))
