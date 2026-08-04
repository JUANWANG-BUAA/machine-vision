"""Single startup file for common project workflows.

Edit TASK and CONFIG_OVERRIDES below, then run:

    conda run -n cv python run.py

Task choices:
  image, folder, benchmark, roi_debug, camera, synthetic

All other options (paths, camera, benchmark sizes, ...) default to
runner.RunSettings; add keyword arguments to RunSettings() below to
change them.
"""

from runner import RunSettings, run


TASK = "folder"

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
    run(RunSettings(task=TASK, config_overrides=CONFIG_OVERRIDES))


if __name__ == "__main__":
    main()
