"""Runner task dispatch."""

from __future__ import annotations

from .benchmark import run_benchmark
from .camera import run_camera
from .measure import run_folder, run_image
from .roi_debug import run_roi_debug
from .synthetic import run_synthetic


TASKS = {
    "image": run_image,
    "folder": run_folder,
    "benchmark": run_benchmark,
    "roi_debug": run_roi_debug,
    "camera": run_camera,
    "synthetic": run_synthetic,
}


def run(settings):
    if settings.task not in TASKS:
        raise SystemExit(f"unknown task={settings.task!r}; choose one of {sorted(TASKS)}")
    TASKS[settings.task](settings)
