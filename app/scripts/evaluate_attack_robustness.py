from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from app.src.config.component_registry import load_config
from app.src.evaluation.robustness import (
    print_report,
    run_full_evaluation,
    save_report,
)


def _build_seed_list(args: argparse.Namespace) -> list[int]:
    explicit_seeds = args.seeds or []
    if explicit_seeds:
        return [int(seed) for seed in explicit_seeds]
    return list(range(args.seed_start, args.seed_start + args.episodes))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RL and deterministic EMS controllers with and without "
            "adversarial attacks, then print a synthesis."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the YAML config file. Defaults to app/src/config/components.yml.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes per scenario when --seeds is not provided.",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="Starting seed used to generate a seed range when --seeds is not provided.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Explicit seed list reused across all scenarios.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports") / "attack_robustness",
        help="Directory where the JSON/CSV report will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = _build_seed_list(args)
    if not seeds:
        raise ValueError("At least one seed must be provided.")

    config = load_config(args.config)

    report = run_full_evaluation(
        config,
        seeds=seeds,
        config_path=str(args.config) if args.config is not None else None,
    )

    run_name = (
        f"attack_robustness_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}"
    )
    saved_paths = save_report(report, args.output_dir, run_name=run_name)
    print_report(report)
    print("Saved report files:")
    for label, path in saved_paths.items():
        print(f"- {label}: {path}")


if __name__ == "__main__":
    main()
