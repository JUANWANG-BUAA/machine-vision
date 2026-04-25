# Lightweight Structure Rescue Design

## Purpose

Restructure this repository as a clear course/experiment project without turning it into a heavy Python package. The project should remain easy to run from the repository root while moving repeated implementation logic into small, named modules.

The immediate goal is not to change AprilTag detection, distance measurement, pose estimation, calibration, or evaluation behavior. The goal is to make the project easier to understand, maintain, and extend.

## Current Problems

The repository has grown from a set of useful scripts into several overlapping subsystems:

- Synthetic image generation and degradation.
- AprilTag detection and measurement.
- Synthetic evaluation and visualization.
- Real camera calibration, undistortion, live distance, and live pose tools.
- Generated datasets, real captures, reports, debug images, and camera profiles.

Most top-level scripts are both command-line entry points and implementation modules. Several concepts are repeated across files:

- ArUco detector creation.
- Image preprocessing.
- Tag object-point definitions.
- PnP solving and reprojection error.
- Pose smoothing and rotation conversion helpers.
- Drawing text, axes, corners, and overlays.
- Camera open and undistortion logic.

This makes the root directory hard to scan and makes behavior changes risky because the same concept may exist in multiple places.

## Design Direction

Use a light layered structure while preserving existing root-level commands.

Root scripts stay in place as compatibility entry points:

```text
simulator.py
dataset_gen.py
measure.py
detect_and_measure.py
eval.py
visualize.py
calibrate_camera.py
capture_calib.py
compare_undistort.py
eval_real_distance.py
eval_6dof.py
live_measure.py
live_pose.py
measure_on_plane.py
```

Over time, these scripts should become thin wrappers:

```text
parse args -> call internal module -> print/save results
```

Reusable logic moves into explicit module directories:

```text
vision/
  __init__.py
  config.py
  camera_profile.py
  detector.py
  geometry.py
  pnp.py
  drawing.py

vision_sim/
  __init__.py
  simulator_core.py
  noise.py
  dataset.py

vision_eval/
  __init__.py
  synthetic.py
  real_distance.py
  pose_6dof.py

vision_real/
  __init__.py
  calibration.py
  capture.py
  undistort.py
  live_pose_core.py
  live_measure_core.py
```

This keeps the project approachable: no packaging requirement, no `pyproject.toml`, and no changed user commands in the first phase.

## Phase 1 Scope

Phase 1 should extract only the highest-value shared logic.

### `vision/detector.py`

Owns AprilTag detector setup and image preprocessing:

- `create_detector(config)`
- `preprocess_image(image, method)`
- `detect_tag(image, detector=None, config=None)`

Consumers include `detect_and_measure.py`, `visualize.py`, `live_pose.py`, and other real-camera scripts.

### `vision/geometry.py`

Owns stable geometry primitives and orientation helpers:

- Tag object points in TL, TR, BR, BL order.
- Euler/rotation conversion helpers currently tied to simulator and evaluation.
- Quaternion helpers used by live pose smoothing.
- Small vector/pose utility functions that do not depend on CLI behavior.

The TL, TR, BR, BL corner ordering must remain unchanged.

### `vision/pnp.py`

Owns PnP-related solving:

- Basic `solvePnP` distance/pose solve.
- Reprojection error calculation.
- IPPE square candidate handling used by live pose.
- Optional temporal candidate selection for live pose stability.

The existing measurement results must remain numerically equivalent unless a later behavior-changing commit explicitly says otherwise.

### `vision/drawing.py`

Owns shared visualization helpers:

- Text overlays.
- Axis drawing.
- Detected corner and edge annotation.

This reduces duplication in `visualize.py`, `live_pose.py`, and `live_measure.py`.

### Compatibility Modules

Root-level `config.py` and `camera_profile.py` should initially remain import-compatible. If their contents move into `vision/`, root files can re-export the public API to avoid breaking existing scripts.

## Out Of Scope For Phase 1

Phase 1 must not:

- Change algorithm behavior.
- Rename or remove root command scripts.
- Move `data/` or `camera_profiles/`.
- Delete generated data.
- Introduce packaging or installation requirements.
- Require users to change README commands.
- Rewrite the entire live camera stack in one pass.

## Migration Strategy

Use small, verifiable commits:

1. Add `vision/` modules for detector, geometry, PnP, and drawing without changing callers.
2. Migrate one low-risk caller at a time.
3. Run focused commands after each migration.
4. Keep root scripts callable throughout.
5. Only after behavior is stable, consider moving simulation, real-camera, and evaluation internals into `vision_sim/`, `vision_real/`, and `vision_eval/`.

Suggested migration order:

1. Extract object points, reprojection error, and basic PnP helpers.
2. Migrate `measure.py` and `detect_and_measure.py`.
3. Extract detector/preprocess helpers and migrate `visualize.py`.
4. Extract drawing helpers.
5. Migrate real-camera scripts where duplication is obvious.
6. Fold `measure_on_plane.py` into the same structure once its intended role is confirmed.

## Verification

After each meaningful migration, run:

```bash
python measure.py --image data/images/test_000.png
python detect_and_measure.py
python eval.py
python visualize.py --max-images 3
python eval_real_distance.py --profile camera_profiles/cam_1920x1080.json --images data/real_distance
```

For live camera scripts, do static import checks unless a camera is intentionally available:

```bash
python live_pose.py --help
python live_measure.py --help
```

The key compatibility requirement is that the old commands continue to work.

## Success Criteria

The restructuring is successful when:

- New contributors can identify entry scripts, reusable logic, real-camera tools, and data assets without reading every file.
- Shared detector, geometry, PnP, and drawing behavior lives in one place.
- Root scripts remain runnable.
- Existing evaluation output remains consistent for unchanged algorithms.
- Further feature work can target small modules instead of large mixed-purpose scripts.

## Risks And Controls

- Import-path breakage: migrate callers one at a time and run commands after each step.
- Silent behavior changes: extract logic first, then compare outputs on known samples.
- Over-engineering: avoid packaging and keep root commands.
- Git history/data bloat: do not reorganize committed data in Phase 1.
- Dirty worktree confusion: keep restructuring commits scoped and do not mix unrelated local edits.
