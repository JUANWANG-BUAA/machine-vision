# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python AprilTag monocular vision simulation and distance measurement pipeline. Core scripts live at the repository root:

- `pipeline_config.json`: single source of truth for camera, tag, dataset, detection, degradation, and output settings.
- `config.py`: typed config loader used by all scripts.
- `simulator.py`, `image_noise.py`, `dataset_gen.py`: synthetic image generation and camera degradation.
- `measure.py`, `detect_and_measure.py`, `eval.py`, `visualize.py`: algorithm registry, detection pipeline, evaluation, and debug visualization.
- `data/`: generated datasets and outputs. Important subdirectories include `data/images/`, `data/dataset/`, `data/results/`, and `data/debug/`.

There is no separate package directory or formal test directory at present.

## Build, Test, and Development Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main workflow:

```bash
python simulator.py
python dataset_gen.py
python measure.py --image data/images/test_000.png
python detect_and_measure.py
python eval.py
python visualize.py --max-images 10
```

Use `--config <path>` on pipeline scripts when testing alternate settings. `dataset_gen.py --no-degrade` is useful for clean baseline samples.

## Coding Style & Naming Conventions

Use Python 3.8+ with 4-space indentation. Prefer clear function names such as `measure_pixel_ratio` and `measure_my_algo`. Algorithm implementations belong in `measure.py` and must register themselves with:

```python
register("my_algo", measure_my_algo, gt="depth")
```

Keep configuration in `pipeline_config.json`; avoid hardcoded camera, tag, or output parameters in scripts. Preserve the TL, TR, BR, BL corner ordering used by simulator, detector, and PnP code.

## Testing Guidelines

No dedicated test framework is configured. Validate changes by running a focused single-image check, then the full pipeline:

```bash
python measure.py --image data/images/test_000.png
python detect_and_measure.py
python eval.py
```

For new algorithms, compare reported error against both clean and degraded datasets. Inspect `data/results/` and `data/debug/` outputs before submitting changes.

## Commit & Pull Request Guidelines

The current branch has no commits, so no repository-specific commit convention is established. Use concise imperative subjects, for example `Add PnP solver configuration`.

Pull requests should describe the algorithm or pipeline behavior changed, list commands run, note any generated data updates, and include screenshots or annotated images when visualization output changes.

## Security & Configuration Tips

Do not commit large regenerated datasets unless required for review. Keep local experiment configs separate from `pipeline_config.json` unless the defaults intentionally change.
