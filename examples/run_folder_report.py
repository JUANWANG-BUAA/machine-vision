"""Generate CSV, JSON summary, plot, and debug images for a labeled folder."""

import _context  # noqa: F401

from runner import RunSettings, run


IMAGE_PATTERNS = ["data/real_distance/*.jpg"]
OUTPUT_DIR = "data/results/examples/folder_report"


if __name__ == "__main__":
    run(RunSettings(
        task="folder",
        image_patterns=IMAGE_PATTERNS,
        output_dir=OUTPUT_DIR,
        save_debug_images=True,
        make_plot=True,
        config_overrides={
            "tag": {"target_ids": None},
            "selection": {"max_tags": None, "sort_by": "distance"},
        },
    ))
