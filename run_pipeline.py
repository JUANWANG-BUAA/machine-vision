"""
One-command pipeline for the AprilTag synthetic dataset workflow.

Runs: dataset_gen → detect_and_measure → eval → visualize

Usage:
  python run_pipeline.py                              # full pipeline
  python run_pipeline.py --config my_config.json      # custom config
  python run_pipeline.py --no-degrade                 # skip degradation
  python run_pipeline.py --steps gen detect           # run only specific steps
"""

import argparse
import subprocess
import sys
import os


STEPS = ["gen", "detect", "eval", "visualize"]


def run_step(name, cmd, desc):
    print(f"\n{'='*60}")
    print(f"  Step: {desc}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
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
    parser.add_argument("--verbose", action="store_true",
                        help="Pass verbose flag to detect_and_measure.")
    args = parser.parse_args()

    py = sys.executable
    script_dir = os.path.dirname(os.path.abspath(__file__))

    def script(name):
        return [py, os.path.join(script_dir, name)]

    # Build commands for each step
    commands = {}

    gen_cmd = script("dataset_gen.py")
    if args.config:
        gen_cmd.extend(["--config", args.config])
    if args.no_degrade:
        gen_cmd.append("--no-degrade")
    if args.seed is not None:
        gen_cmd.extend(["--seed", str(args.seed)])
    commands["gen"] = (gen_cmd, "Generate synthetic dataset")

    detect_cmd = script("detect_and_measure.py")
    if args.config:
        detect_cmd.extend(["--config", args.config])
    if args.verbose:
        detect_cmd.append("--verbose")
    commands["detect"] = (detect_cmd, "Detect tags and run measurement algorithms")

    eval_cmd = script("eval.py")
    if args.config:
        eval_cmd.extend(["--config", args.config])
    commands["eval"] = (eval_cmd, "Evaluate results against ground truth")

    vis_cmd = script("visualize.py")
    if args.config:
        vis_cmd.extend(["--config", args.config])
    commands["visualize"] = (vis_cmd, "Generate debug visualizations")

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
