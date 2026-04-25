# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AprilTag monocular vision simulation and distance measurement system. Generates synthetic AprilTag images with known 6DOF poses, applies realistic camera degradation, then evaluates distance estimation algorithms against ground truth.

## Commands

```bash
# Generate test images (5 cases) → data/images/
python simulator.py
python simulator.py --seed 123                 # override random seed

# Generate dataset from config → data/dataset/
python dataset_gen.py                          # uses pipeline_config.json
python dataset_gen.py --config my_config.json  # custom config
python dataset_gen.py --no-degrade             # disable degradation
python dataset_gen.py --seed 123               # override random seed

# Quick-test a single image (all algorithms, during development)
python measure.py --image data/images/test_000.png
python measure.py --image path/to/real_photo.jpg --camera-profile camera_profiles/my_cam.json

# Camera calibration (checkerboard) → camera_profiles/
# Run detection and distance measurement → data/results/results.json
python detect_and_measure.py
python detect_and_measure.py --config my_config.json
python detect_and_measure.py --dataset data/dataset --output results.json
python detect_and_measure.py --preprocess gaussian --refine
python detect_and_measure.py --demo                  # 跑 dataset 前先跑单图 demo
python detect_and_measure.py --dataset path/to/photos/  # 真实相机模式（需配置 camera_profile）

# Evaluate results against ground truth
python eval.py                                              # prints to stdout + auto-saves report
python eval.py --output reports/result.json                 # custom report path
python eval.py --results data/results/results.json --dataset data/dataset

# Visualize detection intermediates → data/debug/
python visualize.py
python visualize.py --max-images 10
python visualize.py --dataset data/dataset --output data/debug

# Camera calibration (checkerboard) → camera_profiles/
python calibrate_camera.py --images data/calib/*.jpg --pattern 9x6 --square 0.025 --output camera_profiles/my_cam.json

# Interactive checkerboard capture with real-time quality checks → data/calib/
python capture_calib.py --camera 1 --pattern 9x6
python capture_calib.py --camera 1 --width 1920 --height 1080

# Compare calibrated vs uncalibrated distortion correction → data/undistort_compare/
python compare_undistort.py --profile camera_profiles/calib_000.json --images "data/calib/*.jpg"

# Live AprilTag pose preview (real-time camera stream)
python live_pose.py --camera 1 --profile camera_profiles/calib_000.json
python live_pose.py --camera 1 --profile camera_profiles/calib_000.json --raw-detect --pnp-flag IPPE_SQUARE

# Measure distance between points on AprilTag plane
python measure_on_plane.py --camera 1 --profile camera_profiles/cam_1920x1080.json

# Evaluate real-world distance measurements (filenames encode GT)
python eval_real_distance.py --profile camera_profiles/calib_000.json
python eval_real_distance.py --images "data/real_distance/*.jpg" --profile camera_profiles/calib_000.json --labels labels.csv

# Evaluate 6DOF pose on real photos + linear fit → data/results/real_distance/
python eval_6dof.py --profile camera_profiles/calib_000.json
python eval_6dof.py --images "data/real_distance/*.jpg" --profile camera_profiles/calib_000.json

# Real-time distance measurement with optional regression correction
python live_measure.py --camera 1 --profile camera_profiles/calib_000.json
python live_measure.py --camera 1 --profile camera_profiles/calib_000.json --raw-detect --regression none
```

Dependencies: `opencv-python>=4.8.0`, `numpy>=1.24.0` (see `requirements.txt`). Run with conda env `cv`: `conda run -n cv python <script>`.

## Development & Testing

No test framework configured. Validate changes with:
```bash
python measure.py --image data/images/test_000.png   # quick single-image check
python detect_and_measure.py && python eval.py        # full pipeline
```

Use concise imperative commit subjects (e.g., `Add PnP solver configuration`). Include commands run and note any generated data updates. Keep regenerated datasets out of commits unless the PR specifically changes them.

## Configuration System

**Single source of truth**: `pipeline_config.json`. All modules read from `config.py` which loads this file. Every parameter is configurable — no hardcoded values.

Every script supports `--config <path>` to use a custom config file. Some scripts support additional CLI overrides (e.g., `--no-degrade`, `--preprocess`, `--refine`).

| Config section | Controls |
|---|---|
| `camera` | fx, fy, cx, cy, image_width, image_height |
| `tag` | size, family (string name), tag_id |
| `detection` | preprocess method, corner refinement toggle/params |
| `algorithms` | per-method enable/gt_type/flags (e.g., PnP solver variant) |
| `degradation` | per-stage enable toggle + parameter ranges |
| `simulator` | validity thresholds, background color |
| `dataset` | output_dir, sweep definitions |
| `camera_profile` | path to camera calibration JSON, or `null` to use embedded `camera` params (仿真模式) |
| `pipeline` | input_dir, output_dir, debug_dir |

### Adding a New Algorithm

1. Define in `measure.py`:
```python
def measure_my_algo(corners, K, tag_size):
    c = corners[0].reshape(4, 2)
    return {"distance_m": Z, "rvec": None, "tvec": None}

register("my_algo", measure_my_algo, gt="depth")  # or gt="eucl"
```

2. Enable in `pipeline_config.json` under `algorithms`:
```json
"my_algo": {"enabled": true, "gt_type": "depth"}
```

3. Quick-test with a single image:
```bash
python measure.py --image data/images/test_000.png
```

4. Run full pipeline:
```bash
python detect_and_measure.py && python eval.py
```

`detect_and_measure.py` and `eval.py` auto-discover it.

### Algorithm Parameters

Algorithms can declare configurable parameters in `pipeline_config.json`:
```json
"my_algo": {
    "enabled": true,
    "gt_type": "depth",
    "params": {"threshold": 0.05, "max_iter": 10}
}
```

Read them at runtime in your algorithm:
```python
cfg = get_config()
threshold = cfg.algorithms.get_params("my_algo").get("threshold", 0.05)
```

## Architecture

**Pipeline (synthetic mode)**: `simulator.py` → `dataset_gen.py` → `detect_and_measure.py` → `eval.py` → `visualize.py`

**Dual-mode operation**: Every script that processes images has two modes — (a) **synthetic** mode uses embedded camera params and loads GT from sidecar `.json` files; (b) **real camera** mode loads a `CameraProfile` (calibrated K + dist_coeffs) and treats image filenames as the key, with no GT files.

**Shared `vision/` package**: Extracted helpers used by all measurement scripts to avoid duplication:

| Module | Provides |
|--------|----------|
| `vision/detector.py` | `create_detector()`, `preprocess_image()`, `detect_tag()` |
| `vision/geometry.py` | `tag_object_points()`, `dist_coeffs_array()`, quaternion ops (`normalize`, `align`, `lerp`, `angle_deg`) |
| `vision/pnp.py` | `solve_tag_pnp()`, `solve_pose_stable()` (IPPE_SQUARE + temporal hold), `compute_reprojection_error()`, `rvec_to_quat()` / `quat_to_euler_deg()` |
| `vision/camera.py` | `open_camera()`, `UndistortCache` (cached distortion-remap maps per resolution) |
| `vision/drawing.py` | `draw_text()`, `draw_axes()` — OpenCV overlay helpers |

`live_pose.py` historically duplicates some of these (quaternion, solve_pose_stable) — the `vision/` package is the canonical source for new code.

### Anti-Jump Filtering (real-time pose tools)

`live_pose.py` / `live_measure.py` use a multi-stage smoothing pipeline:
1. **PoseSmoother**: exponential moving average of quaternion (SLERP) + tvec (linear)
2. **Temporal hold** in `solve_pose_stable()`: IPPE_SQUARE returns up to 4 candidate poses; reject candidates whose rotation/translation jumps exceed thresholds, holding previous pose instead
3. Configurable via CLI: `--smooth-alpha`, `--max-rot-jump`, `--max-trans-jump`

| File | Role |
|------|------|
| `config.py` | Config classes + JSON loader. All modules import `get_config()`. **`get_config()` caches globally** — call `reload_config(path)` to force reload. Backward-compat exports: `K`, `IMAGE_W`, `IMAGE_H`, `TAG_SIZE`, `TAG_FAMILY`. |
| `pipeline_config.json` | Central config file. Edit this to change any parameter without touching code. |
| `simulator.py` | Core engine. `simulate(x,y,z,yaw,pitch,roll)` renders tag + JSON annotation. |
| `image_noise.py` | Camera degradation pipeline: lens distortion → defocus blur → sensor noise → brightness jitter → JPEG compression. All params from config. |
| `dataset_gen.py` | Generates parametric sweeps from config. Supports `--config`, `--no-degrade`, `--output-dir`. |
| `detect_and_measure.py` | Detection (aruco) + iterates registered algorithms from `measure.py`. Supports `--config`, `--dataset`, `--output`, `--preprocess`, `--refine`. When run as `__main__`, always processes a single demo image (`data/images/test_000.png`) before the full dataset. |
| `measure.py` | **Algorithm registry.** Interface: `fn(corners, K, tag_size) -> {"distance_m", "rvec", "tvec"}`. Extra keys in return dict flow through to `results.json`. Built-in: `pixel_ratio` (gt=depth), `pnp` (gt=eucl). |
| `eval.py` | Auto-discovers `distance_*` keys, evaluates against GT from registry. Supports `--config`, `--results`, `--dataset`, `--output`. Default report: `data/results/report_TIMESTAMP.json`. |
| `visualize.py` | Debug visualization: corners, edge lengths, PnP axes, GT overlay. Supports `--config`, `--dataset`, `--output`, `--max-images`. |
| `camera_profile.py` | CameraProfile dataclass — K, dist_coeffs, resolution scaling, JSON save/load. No cv2 dependency. |
| `calibrate_camera.py` | Checkerboard camera calibration. `python calibrate_camera.py --images *.jpg --pattern 9x6 --square 0.025` → camera profile JSON. |
| `capture_calib.py` | Interactive checkerboard capture with live quality checks (blur, coverage, brightness, margin). Saves validated frames to `data/calib/`. |
| `compare_undistort.py` | Side-by-side original/undistorted images; measures reprojection error with and without distortion model. Outputs metrics CSV + summary JSON. |
| `live_pose.py` | Real-time camera feed pose preview. Uses IPPE_SQUARE solver, temporal pose smoothing (quaternion SLERP), configurable anti-jump filtering. |
| `eval_real_distance.py` | Evaluates real-world distance accuracy. Parses GT distance from filenames (`d050`=0.50m) or `--labels` CSV. Outputs per-method summary + linear fit. |
| `eval_6dof.py` | Real-photo 6DOF pose evaluation: PnP tvec + Euler angles relative to front-facing, with linear regression and CSV output. |
| `live_measure.py` | Real-time PnP distance with optional regression correction. Undistorts each frame before detection (or `--raw-detect`). |
| `measure_on_plane.py` | Interactive coplanar measurement. Click two points on the camera feed → 3D distance on the AprilTag plane. |
| `_writer.py` | Utility: reads stdin and writes to a file (`python -c "..." | python _writer.py output.txt`). |

### Coordinate Systems (consistent across all files)

- World {W}: origin at tag center, X-right, Y-up, Z-outward (toward camera)
- Camera {C}: X-right, Y-down, Z-forward (optical axis)
- Image: u-right, v-down (standard pixel coords)
- Zero pose (yaw=pitch=roll=0): camera on the tag's Z-axis, looking at tag center

Euler angles: Yaw=rotate around Y_W, Pitch=rotate around X_W, Roll=rotate around Z_W. Applied as `R = R_roll @ R_pitch @ R_yaw @ R_flip`, where `R_flip = diag(1, -1, -1)` converts from world Y-up to camera Y-down.

### Corner Ordering

All corners (both 3D object points and 2D projections) follow: **TL → TR → BR → BL** (clockwise from top-left in world coords). Changing it breaks PnP.

### Validity Rules (simulator)

Configurable via `simulator.validity` in `pipeline_config.json`:
- Front-facing: tag normal within threshold° of camera axis
- Fully in frame: all projected corners within image bounds
- Minimum edge length ≥ min_edge_px
- Depth > min_depth

### JSON Annotation Schema (output of `simulate()`)

```json
{
  "pose_world": {
    "position_m": {"x": 0, "y": 0, "z": 1.0},
    "orientation_deg": {"yaw": 0, "pitch": 0, "roll": 0},
    "distance_euclidean_m": 1.0,
    "distance_depth_m": 1.0
  },
  "rotation_cam": {"rvec": [0.0, 0.0, 0.0]},
  "projection": {"corners_2d": [[u0,v0],[u1,v1],[u2,v2],[u3,v3]], "avg_edge_px": 160.0},
  "validity": {"depth": true, "in_frame": true, "min_edge_px": 160, "avg_edge_px": 160, "scale_ok": true, "front_facing": true},
  "valid": true
}
```

## Data Layout

```
data/
  dataset/          # Generated by dataset_gen.py
    *.png / *.json  # Per-sample image + ground truth
    sample_list.json  # Flat JSON array of sample name strings
  images/           # Test images from simulator.py
  results/          # detect_and_measure.py + eval.py output
    results.json        # detection + measurement results
    report_*.json       # eval.py auto-generated evaluation reports
    real_distance/      # eval_6dof.py outputs (CSV, regression plots)
  debug/            # visualize.py output (annotated PNGs + intermediates.json)
  calib/            # Checkerboard calibration images (from capture_calib.py)
  undistort_compare/ # compare_undistort.py side-by-side visuals + metrics
  real/             # Saved frames from live_pose.py
  real_distance/    # Real-world evaluation images (eval_real_distance.py)
camera_profiles/    # Camera calibration JSON files (CameraProfile format)
```
