"""Synthetic experiment runner."""

from __future__ import annotations

from experiment.pipeline import main as pipeline_main


def run_synthetic(settings):
    argv = ["--steps", *settings.synthetic_steps]
    if settings.synthetic_config:
        argv.extend(["--config", settings.synthetic_config])
    if settings.synthetic_no_degrade:
        argv.append("--no-degrade")
    returncode = pipeline_main(argv)
    if returncode != 0:
        raise SystemExit(returncode)
