"""One-command pipeline for the synthetic dataset workflow.

Runs: experiment.dataset -> experiment.detect -> experiment.evaluate

Usage:
  python -m experiment.pipeline
  python -m experiment.pipeline --config my_config.json
  python -m experiment.pipeline --no-degrade
  python -m experiment.pipeline --steps gen detect
"""

import argparse
import os
import subprocess
import sys


STEPS = ["gen", "detect", "eval"]
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_step(name, cmd, desc):
    print(f"\n{'='*60}")
    print(f"  Step: {desc}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=ROOT_DIR)
    if result.returncode != 0:
        print(f"\n[ERROR] Step '{desc}' failed (exit code {result.returncode})")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Run the full AprilTag synthetic pipeline.")
    parser.add_argument("--config", default=None, help="Pipeline config path.")
    parser.add_argument("--no-degrade", action="store_true",
                        help="Disable degradation in dataset generation.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for dataset generation.")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS,
                        help=f"Which steps to run (default: all). Choices: {STEPS}")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-image detection details.")
    args = parser.parse_args()

    py = sys.executable
    def module(name):
        return [py, "-m", name]

    # Build commands for each step
    commands = {}

    gen_cmd = module("experiment.dataset")
    if args.config:
        gen_cmd.extend(["--config", args.config])
    if args.no_degrade:
        gen_cmd.append("--no-degrade")
    if args.seed is not None:
        gen_cmd.extend(["--seed", str(args.seed)])
    commands["gen"] = (gen_cmd, "Generate synthetic dataset")

    detect_cmd = module("experiment.detect")
    if args.config:
        detect_cmd.extend(["--config", args.config])
    if args.quiet:
        detect_cmd.append("--quiet")
    commands["detect"] = (detect_cmd, "Detect tags and run measurement algorithms")

    eval_cmd = module("experiment.evaluate")
    if args.config:
        eval_cmd.extend(["--config", args.config])
    commands["eval"] = (eval_cmd, "Evaluate results against ground truth")

    # Run selected steps
    print(f"\n  AprilTag Pipeline — running {len(args.steps)} step(s)")
    print(f"  Config: {args.config or 'pipeline_config.json (default)'}")
    print(f"  Steps:  {' → '.join(args.steps)}")

    for step in args.steps:
        cmd, desc = commands[step]
        ok = run_step(step, cmd, desc)
        if not ok:
            raise SystemExit(f"\nPipeline stopped at step: {desc}")

    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
