# Lightweight Structure Rescue Design

Status: superseded by the current package layout.

## Current Layout

| Path | Role |
| --- | --- |
| `run.py` | Single root launcher with hand-written task/path/options. |
| `runner/` | User workflows: measure, evaluate, plot, ROI debug, benchmark, camera, synthetic. |
| `release/` | External SDK for live integration. |
| `vision/` | Shared detector, geometry, PnP, drawing, algorithm registry. |
| `experiment/` | Synthetic dataset, detection, evaluation, pipeline. |
| `sim/` | Synthetic rendering and degradation. |
| `calib/` | Capture, calibration, undistortion, camera profile. |
| `tools/` | Optional interactive tools. |

## Replaced Root Scripts

| Old root script | Current module |
| --- | --- |
| `measure.py` | `python -m vision.measure` |
| `dataset_gen.py` | `python -m experiment.dataset` |
| `detect_and_measure.py` | `python -m experiment.detect` |
| `eval.py` | `python -m experiment.evaluate` |
| `run_pipeline.py` | `python -m experiment.pipeline` |
| `measure_on_plane.py` | `python -m tools.plane_measure` |

The deleted live/evaluation/debug scripts were folded into `release/`, `runner/`, or removed as duplicate experiment code.

## Verification

```bash
python run.py
python -m vision.measure --image data/images/test_000.png
python -m experiment.pipeline --help
python -m release.cli --image data/real_distance/d050_001.jpg --compact
python -m compileall run.py runner release vision experiment sim calib tools
```

## Commit Criteria

- Root remains thin.
- New public workflow goes through `run.py`.
- New reusable logic lives in a named package module.
- Generated data and calibration captures stay out of git.
- ROI/multi-tag behavior changes include `runner/roi_debug.py` verification.
