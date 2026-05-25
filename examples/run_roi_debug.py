"""Generate a synthetic ROI debug sequence."""

import _context  # noqa: F401

from runner import RunSettings, run


OUTPUT_DIR = "data/results/examples/roi_debug"


if __name__ == "__main__":
    run(RunSettings(
        task="roi_debug",
        output_dir=OUTPUT_DIR,
    ))
