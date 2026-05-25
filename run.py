"""Single startup file for common project workflows.

Edit values below, then run:

    conda run -n cv python run.py

Task choices:
  image, folder, benchmark, roi_debug, camera, synthetic
"""

from runner import RunSettings, run


TASK = "folder"

CONFIG_PATH = "release/default_config.json"
OUTPUT_DIR = "data/results/run"

IMAGE_PATH = "data/real_distance/d050_001.jpg"
IMAGE_PATTERNS = ["data/real_distance/*.jpg"]
ROI = None  # (x, y, w, h), or None.

SAVE_DEBUG_IMAGES = True
MAKE_PLOT = True

BENCHMARK_FRAMES = 300
BENCHMARK_WARMUP = 10

CAMERA_INDEX = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
SHOW_CAMERA_WINDOW = True

SYNTHETIC_CONFIG = None
SYNTHETIC_NO_DEGRADE = False
SYNTHETIC_STEPS = ["gen", "detect", "eval"]

CONFIG_OVERRIDES = {
    "tag": {
        "target_ids": None,  # None accepts all IDs; [0] accepts only tag 0.
    },
    "selection": {
        "max_tags": None,   # None returns all target tags; 1 returns selected first.
        "sort_by": "distance",
    },
    "detection": {
        "dynamic_roi": {
            "enabled": False,
            "expand": 1.5,
            "miss_fallback": 3,
            "full_scan_interval": 10,
        },
    },
    "pose": {
        "pnp_flag": "IPPE_SQUARE",
        "stable": True,
        "smooth_alpha": 1.0,  # 1.0 disables extra smoothing.
        "max_rot_jump_deg": 45.0,
        "max_trans_jump_m": 0.20,
    },
}


def main():
    run(RunSettings(
        task=TASK,
        config_path=CONFIG_PATH,
        output_dir=OUTPUT_DIR,
        image_path=IMAGE_PATH,
        image_patterns=IMAGE_PATTERNS,
        roi=ROI,
        save_debug_images=SAVE_DEBUG_IMAGES,
        make_plot=MAKE_PLOT,
        benchmark_frames=BENCHMARK_FRAMES,
        benchmark_warmup=BENCHMARK_WARMUP,
        camera_index=CAMERA_INDEX,
        camera_width=CAMERA_WIDTH,
        camera_height=CAMERA_HEIGHT,
        show_camera_window=SHOW_CAMERA_WINDOW,
        synthetic_config=SYNTHETIC_CONFIG,
        synthetic_no_degrade=SYNTHETIC_NO_DEGRADE,
        synthetic_steps=SYNTHETIC_STEPS,
        config_overrides=CONFIG_OVERRIDES,
    ))


if __name__ == "__main__":
    main()
