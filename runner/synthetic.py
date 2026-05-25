"""Synthetic experiment runner."""

from __future__ import annotations

import subprocess
import sys


def run_synthetic(settings):
    cmd = [sys.executable, "-m", "experiment.pipeline", "--steps", *settings.synthetic_steps]
    if settings.synthetic_config:
        cmd.extend(["--config", settings.synthetic_config])
    if settings.synthetic_no_degrade:
        cmd.append("--no-degrade")
    subprocess.run(cmd, check=True)
