"""
Measure what the batteries do in the hours in which a controller sheds load.

    python -m app.scripts.shedding_hours --out results/main/shedding_hours.csv \
        --pairs mpc:noise mpc:models/atk_mpc_s0 models/rl_s0:bias_optimistic

Each pair is `<controller>:<attack>`, with the names `evaluate` accepts, or
`none` for a run without attack. The output has one row per pair: the share of
all hours in which the import is at its limit, the loss-of-load hours and the
energy not served per episode, and the share of that energy shed while the
batteries were charging, idle or discharging.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from app.scripts.evaluate import SCRIPTED_ATTACKS
from app.src.evaluation.benchmark import LOSS_OF_LOAD_THRESHOLD_KWH
from app.src.factory import build_attacker, build_ems, build_env, load_config

IDLE_KW = 1e-6
# An import within this distance of the limit counts as being at the limit.
AT_LIMIT_KW = 0.1


def shedding_profile(
    config: dict, controller: str, attack: str, epsilon: float, seeds: list[int]
) -> dict:
    spec = None
    if attack != "none":
        base = SCRIPTED_ATTACKS.get(attack, {"type": "rl", "model_path": attack})
        spec = {**base, "epsilon": epsilon}
    env = build_env(config, attacker=build_attacker(spec))
    ems = build_ems(config, controller)
    hours = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ems.reset()
        truncated = False
        while not truncated:
            obs, _, _, truncated, info = env.step(ems.decide(obs))
            hours.append(
                (info["unserved_kwh"], info["battery_power"], info["grid_power"])
            )
    unserved, battery, grid = np.array(hours).T
    at_limit = grid >= config["grid"]["max_import_kw"] - AT_LIMIT_KW
    shed = unserved > LOSS_OF_LOAD_THRESHOLD_KWH
    total = unserved[shed].sum()

    def share(mask) -> float:
        return round(float(unserved[shed & mask].sum() / total), 4) if total else 0.0

    return {
        "share_of_hours_at_import_limit": round(float(at_limit.mean()), 4),
        "loss_of_load_hours": round(float(shed.sum() / len(seeds)), 2),
        "unserved_kwh": round(float(unserved.sum() / len(seeds)), 2),
        "share_while_charging": share(battery < -IDLE_KW),
        "share_while_idle": share(np.abs(battery) <= IDLE_KW),
        "share_while_discharging": share(battery > IDLE_KW),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    rows = []
    for pair in args.pairs:
        controller, attack = pair.split(":")
        if controller not in config["controllers"]:
            config["controllers"][controller] = {"type": "rl", "model_path": controller}
        rows.append(
            {
                "controller": controller,
                "attack": attack,
                "epsilon": 0.0 if attack == "none" else args.epsilon,
                "episodes": len(seeds),
                **shedding_profile(config, controller, attack, args.epsilon, seeds),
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
