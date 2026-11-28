"""
Evaluate controllers under attacks and save one row per episode.

    python -m app.scripts.evaluate --out results/main \
        --controllers mpc mpc_robust models/rl_s0 \
        --attacks noise bias_optimistic bias_pessimistic models/atk_mpc_s0 \
        --epsilons 0.05 0.1 0.2

A controller is a name from `controllers` in config.yml or the path of a saved
SAC controller. An attack is `noise`, `bias_optimistic`, `bias_pessimistic` or
the path of a saved SAC attacker. The clean (no attack) scenario always runs.
"""

import argparse
from pathlib import Path

from app.src.evaluation.benchmark import run_benchmark, save_results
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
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
    rows = run_benchmark(config, args.controllers, attacks, seeds, args.workers)
    out_dir = save_results(rows, args.out, config, model_paths)
    print(f"Saved {len(rows)} episodes to {out_dir}")


if __name__ == "__main__":
    main()
