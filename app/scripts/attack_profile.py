"""
Measure what each learned attacker does to each group of sensors.

    python -m app.scripts.attack_profile --out results/main/attack_profiles.csv \
        --pairs mpc:models/atk_mpc_s0 models/rl_s0:models/atk_rl_s0

Each pair is `<controller>:<attacker>`. For every pair the controller runs
under the attacker, and the relative error `seen / true - 1` of every reading
is recorded in units of the budget (so values lie in [-1, 1]). The output has
one row per pair and sensor group with the mean signed error and the mean
absolute error.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.src.factory import build_attacker, build_ems, build_env, load_config

GROUPS = {
    "power": "load",
    "soc": "soc",
    "price": "price",
    "cloud_cover": "cloud cover",
    "wind_speed": "wind speed",
}


def sensor_group(path: tuple[str, ...]) -> str:
    if path[-1] == "available_power":
        return "pv power" if path[0].startswith("solar") else "wind power"
    return GROUPS[path[-1]]


def profile(
    config: dict, controller: str, attacker: str, epsilon: float, seeds: list[int]
) -> dict:
    spec = {"type": "rl", "epsilon": epsilon, "model_path": attacker}
    env = build_env(config, attacker=build_attacker(spec))
    ems = build_ems(config, controller)
    errors = defaultdict(list)
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ems.reset()
        truncated = False
        while not truncated:
            seen, true = env.codec.flatten(obs), env.true_observation
            for i in env.codec.sensor_idx:
                if abs(true[i]) > 1e-6:
                    group = sensor_group(env.codec.paths[i])
                    errors[group].append((seen[i] / true[i] - 1.0) / epsilon)
            obs, _, _, truncated, _ = env.step(ems.decide(obs))
    return {
        group: (float(np.mean(values)), float(np.mean(np.abs(values))))
        for group, values in errors.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    rows = []
    for pair in args.pairs:
        controller, attacker = pair.split(":")
        if controller not in config["controllers"]:
            config["controllers"][controller] = {"type": "rl", "model_path": controller}
        result = profile(config, controller, attacker, args.epsilon, seeds)
        for group, (signed, absolute) in sorted(result.items()):
            rows.append(
                {
                    "controller": controller,
                    "attacker": attacker,
                    "epsilon": args.epsilon,
                    "sensor_group": group,
                    "mean_signed_error": round(signed, 4),
                    "mean_abs_error": round(absolute, 4),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
