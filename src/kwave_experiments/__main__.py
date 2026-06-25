"""Command-line entry point for the experiment suite."""

import argparse
import os
from pathlib import Path

from .config import load_experiment
from .plotting import save_image
from .reconstruction import reconstruct
from .runner import run_experiment
from .source_runner import run_sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k-Wave Python and Zea experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run one experiment configuration.")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=Path("results"))
    all_cases = commands.add_parser("all", help="Run all configurations.")
    all_cases.add_argument("--experiments", type=Path, default=Path("experiments"))
    all_cases.add_argument("--out", type=Path, default=Path("results"))
    rebuild = commands.add_parser("reconstruct", help="Reconstruct an existing Zea acquisition.")
    rebuild.add_argument("acquisition", type=Path)
    rebuild.add_argument("--out", type=Path, default=Path("results") / "reconstructed.png")
    rebuild.add_argument("--assumed-speed", type=float)
    args = parser.parse_args()
    os.environ.setdefault("KERAS_BACKEND", "jax")

    if args.command == "reconstruct":
        if args.assumed_speed is not None and not 0 < args.assumed_speed < float("inf"):
            parser.error("--assumed-speed must be positive and finite.")
        image = reconstruct(args.acquisition, sound_speed_m_s=args.assumed_speed)
        save_image(image, args.out, title=args.acquisition.stem)
        print(f"Reconstruction → {args.out}")
        return

    if args.command == "run":
        configs = [args.config]
    else:
        configs = sorted([*args.experiments.glob("*/config.json"),
                          *args.experiments.glob("*/sources.json")])
    if not configs:
        parser.error(f"No experiment configurations found in {args.experiments}.")
    for config in configs:
        output = args.out / config.parent.name
        if config.name == "sources.json":
            records = run_sources(config, output)
        else:
            records = run_experiment(load_experiment(config), output)
        print(f"{config.parent.name}: {len(records)} case(s) → {output / 'summary.json'}")


if __name__ == "__main__":
    main()
