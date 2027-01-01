"""
Train a SAC controller or a SAC attacker.

    python -m app.scripts.train controller --out models/rl_s0 --seed 0
    python -m app.scripts.train attacker --victim mpc --epsilon 0.1 --out models/atk_mpc_s0 --seed 0
    python -m app.scripts.train controller --out models/rl_adv_s0 --seed 0 \
        --init models/rl_s0 --epsilon 0.1 --attackers models/atk_rl_s0
"""

import argparse
from pathlib import Path

import torch

from app.src.attacks.rl_attacker import RLAttacker
from app.src.attacks.scripted import BiasAttacker, MixtureAttacker, NoiseAttacker
from app.src.factory import build_ems, load_config
from app.src.rl.train import train_attacker, train_controller


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("role", choices=["controller", "attacker"])
    parser.add_argument(
        "--out", required=True, help="Output model path without extension."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads.")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Attack budget.")
    parser.add_argument(
        "--victim",
        help="attacker: name of the controller to attack, or a saved RL controller path.",
    )
    parser.add_argument(
        "--init", help="Saved controller or attacker to continue training from."
    )
    parser.add_argument(
        "--attackers",
        nargs="*",
        default=None,
        help=(
            "controller: train under attack. Each episode draws one attacker from "
            "noise, optimistic bias, pessimistic bias and these saved RL attackers, "
            "or no attack with probability --clean-prob."
        ),
    )
    parser.add_argument("--clean-prob", type=float, default=0.2)
    parser.add_argument(
        "--validate-every",
        type=int,
        default=10_000,
        help="Steps between two validation points in <out>_curve.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    config = load_config(args.config)

    if args.role == "attacker":
        if not args.victim:
            raise SystemExit("--victim is required for role 'attacker'")
        if args.victim not in config["controllers"]:
            config["controllers"][args.victim] = {
                "type": "rl",
                "model_path": args.victim,
            }
        victim = build_ems(config, args.victim)
        train_attacker(
            config,
            victim,
            args.epsilon,
            args.out,
            args.timesteps,
            args.seed,
            args.init,
            args.device,
            args.validate_every,
        )
        return

    def attacker_pool() -> MixtureAttacker | None:
        if args.attackers is None:
            return None
        pool = [
            NoiseAttacker(args.epsilon),
            BiasAttacker(args.epsilon, "optimistic"),
            BiasAttacker(args.epsilon, "pessimistic"),
            *(RLAttacker(args.epsilon, path) for path in args.attackers),
        ]
        return MixtureAttacker(pool, clean_prob=args.clean_prob)

    train_controller(
        config,
        args.out,
        args.timesteps,
        args.seed,
        attacker_pool(),
        args.init,
        args.device,
        args.validate_every,
        attacker_pool(),
    )


if __name__ == "__main__":
    main()
