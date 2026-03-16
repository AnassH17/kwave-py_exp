"""Command-line entry point for the experiment suite."""

import argparse
import os
from pathlib import Path

from .config import load_experiment
from .runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k-Wave Python and Zea experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run one experiment configuration.")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=Path("results"))
    all_cases = commands.add_parser("all", help="Run all configurations.")
    all_cases.add_argument("--experiments", type=Path, default=Path("experiments"))
    all_cases.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    os.environ.setdefault("KERAS_BACKEND", "jax")

    configs = [args.config] if args.command == "run" else sorted(args.experiments.glob("*/config.json"))
    if not configs:
        parser.error(f"No experiment configurations found in {args.experiments}.")
    for config in configs:
        output = args.out / config.parent.name
        records = run_experiment(load_experiment(config), output)
        print(f"{config.parent.name}: {len(records)} case(s) → {output / 'summary.json'}")


if __name__ == "__main__":
    main()
