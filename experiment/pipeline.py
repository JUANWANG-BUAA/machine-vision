"""One-command pipeline for the synthetic dataset workflow.

Runs in-process: experiment.dataset -> experiment.detect -> experiment.evaluate

Usage:
  python -m experiment.pipeline
  python -m experiment.pipeline --config my_config.json
  python -m experiment.pipeline --no-degrade
  python -m experiment.pipeline --steps gen detect

Programmatic use (returns an exit code instead of raising SystemExit):
  from experiment.pipeline import main
  rc = main(["--steps", "gen", "detect"])
"""

import argparse
import os
from datetime import datetime

from experiment import dataset, detect, evaluate
from experiment.config import Config


STEPS = ["gen", "detect", "eval"]


def _step_functions(config, quiet):
    """Build the step table bound to a single explicit Config instance."""

    def run_gen():
        dataset.generate(config)

    def run_detect():
        detect.process_dataset(config=config, verbose=not quiet)

    def run_eval():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(config.pipeline.output_dir,
                                   f"report_{ts}.json")
        evaluate.evaluate(config=config, output_path=output_path)

    return {
        "gen": ("Generate synthetic dataset", run_gen),
        "detect": ("Detect tags and run measurement algorithms", run_detect),
        "eval": ("Evaluate results against ground truth", run_eval),
    }


def main(argv=None):
    """Run the pipeline in-process.

    Args:
        argv: CLI-style argument list (None -> parse sys.argv).

    Returns:
        0 on success, 1 if a step failed. Safe to call repeatedly: the
        Config is constructed per call and passed down explicitly, so the
        get_config() global cache is never touched.
    """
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
    args = parser.parse_args(argv)

    # Explicit per-call Config; never rely on the get_config() global cache.
    config = Config(args.config)
    if args.no_degrade:
        config.override("degradation", "enabled", False)
    if args.seed is not None:
        config.override("simulator", "random_seed", args.seed)

    steps = _step_functions(config, args.quiet)

    print(f"\n  AprilTag Pipeline — running {len(args.steps)} step(s)")
    print(f"  Config: {args.config or 'pipeline_config.json (default)'}")
    print(f"  Steps:  {' → '.join(args.steps)}")

    for step in args.steps:
        desc, fn = steps[step]
        print(f"\n{'='*60}")
        print(f"  Step: {desc}")
        print(f"{'='*60}\n")
        try:
            fn()
        except Exception as exc:
            print(f"\n[ERROR] Step '{step}' ({desc}) failed: "
                  f"{type(exc).__name__}: {exc}")
            return 1

    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
