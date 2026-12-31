"""
Evaluate controllers under attacks and save one row per episode.

    python -m app.scripts.evaluate --out results/main \
        --controllers mpc mpc_robust models/rl_s0 \
        --attacks noise bias_optimistic bias_pessimistic models/atk_mpc_s0 \
        --epsilons 0.05 0.1 0.2

A controller is a name from `controllers` in config.yml or the path of a saved
SAC controller. An attack is `noise`, `bias_optimistic`, `bias_pessimistic` or
the path of a saved SAC attacker. The clean (no attack) scenario always runs.

With `--append`, scenarios already saved in the output directory are kept and
only the missing ones run. Code, config and episode seeds must be unchanged.
"""

import argparse
from pathlib import Path

from app.src.evaluation.benchmark import (
    code_changed_since,
    load_results,
    run_benchmark,
    save_results,
)
from app.src.factory import load_config

SCRIPTED_ATTACKS = {
    "noise": {"type": "noise"},
    "bias_optimistic": {"type": "bias", "mode": "optimistic"},
    "bias_pessimistic": {"type": "bias", "mode": "pessimistic"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--controllers", nargs="+", required=True)
    parser.add_argument("--attacks", nargs="*", default=[])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000,
        help="Episodes use seeds seed-start .. seed-start + episodes - 1.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--charge-interlock",
        action="store_true",
        help="Plant with a local protection that cuts battery charging before load is shed.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep the scenarios saved in --out and run only the missing ones.",
    )
    return parser.parse_args()


def load_saved_run(
    out: Path, seeds: list[int], grid: dict
) -> tuple[list[dict], dict | None]:
    """Rows and provenance of the run in ``out``, checked to be extendable with ``seeds`` and ``grid``."""
    if not (out / "episodes.csv").exists():
        return [], None
    rows, provenance = load_results(out)
    if {int(row["seed"]) for row in rows} != set(seeds):
        raise SystemExit("--append needs the episode seeds of the saved run.")
    if code_changed_since(provenance["git_commit"]):
        raise SystemExit("--append needs the code and config of the saved run.")
    if provenance["config"]["grid"] != grid:
        raise SystemExit("--append needs the grid settings of the saved run.")
    return rows, provenance


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.charge_interlock:
        config["grid"]["charge_interlock"] = True
    model_paths = []

    for controller in args.controllers:
        if controller not in config["controllers"]:
            config["controllers"][controller] = {"type": "rl", "model_path": controller}
            model_paths.append(controller)

    attacks = [{"name": "none", "spec": None}]
    for attack in args.attacks:
        if attack in SCRIPTED_ATTACKS:
            base = SCRIPTED_ATTACKS[attack]
        else:
            base = {"type": "rl", "model_path": attack}
            model_paths.append(attack)
        for epsilon in args.epsilons:
            attacks.append({"name": attack, "spec": {**base, "epsilon": epsilon}})

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    saved, previous = (
        load_saved_run(args.out, seeds, config["grid"]) if args.append else ([], None)
    )
    skip = frozenset(
        (row["controller"], row["attack"], float(row["epsilon"])) for row in saved
    )
    rows = run_benchmark(config, args.controllers, attacks, seeds, args.workers, skip)
    out_dir = save_results(saved + rows, args.out, config, model_paths, previous)
    print(
        f"Saved {len(rows)} new episodes ({len(saved) + len(rows)} in total) to {out_dir}"
    )


if __name__ == "__main__":
    main()
