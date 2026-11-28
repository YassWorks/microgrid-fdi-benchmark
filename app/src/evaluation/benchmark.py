import csv
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from app.src.factory import build_attacker, build_ems, build_env

EPISODE_FIELDS = [
    "controller",
    "attack",
    "epsilon",
    "seed",
    "hours",
    "operating_cost",
    "unserved_kwh",
    "loss_of_load_hours",
    "total_cost",
    "energy_cost",
    "grid_fee",
    "battery_wear",
    "import_kwh",
    "export_kwh",
    "curtailed_kwh",
    "spilled_kwh",
    "battery_throughput_kwh",
]

# Unserved energy below this many kWh in an hour is rounding, not a loss-of-load hour.
LOSS_OF_LOAD_THRESHOLD_KWH = 1e-3


def run_episode(env, ems, seed: int) -> dict:
    """Run one episode and return its totals."""
    obs, _ = env.reset(seed=seed)
    ems.reset()

    totals = dict.fromkeys(EPISODE_FIELDS[4:], 0.0)
    truncated = False
    while not truncated:
        obs, _, _, truncated, info = env.step(ems.decide(obs))
        totals["hours"] += 1
        totals["operating_cost"] += info["operating_cost"]
        totals["unserved_kwh"] += info["unserved_kwh"]
        totals["loss_of_load_hours"] += (
            info["unserved_kwh"] > LOSS_OF_LOAD_THRESHOLD_KWH
        )
        totals["total_cost"] += info["cost"]
        totals["energy_cost"] += info["energy_cost"]
        totals["grid_fee"] += info["grid_fee"]
        totals["battery_wear"] += info["battery_wear"]
        totals["import_kwh"] += max(0.0, info["grid_power"])
        totals["export_kwh"] += max(0.0, -info["grid_power"])
        totals["curtailed_kwh"] += info["curtailed_kwh"]
        totals["spilled_kwh"] += info["spilled_kwh"]
        totals["battery_throughput_kwh"] += info["battery_throughput_kwh"]
    return totals


def evaluate_scenario(
    config: dict, controller: str, attack: dict, seeds: list[int]
) -> list[dict]:
    """
    Run one controller under one attack for every seed.

    ``attack`` is ``{"name": ..., "spec": <build_attacker spec or None>}``.
    The seed fixes weather, load and price, so two scenarios with the same
    seed face the same conditions.
    """
    spec = attack.get("spec")
    env = build_env(config, attacker=build_attacker(spec))
    ems = build_ems(config, controller)
    rows = []
    for seed in seeds:
        row = {
            "controller": controller,
            "attack": attack["name"],
            "epsilon": spec["epsilon"] if spec else 0.0,
            "seed": seed,
        }
        row.update(run_episode(env, ems, seed))
        rows.append(row)
    return rows


def _evaluate_star(args: tuple) -> list[dict]:
    return evaluate_scenario(*args)


def run_benchmark(
    config: dict,
    controllers: list[str],
    attacks: list[dict],
    seeds: list[int],
    workers: int = 1,
) -> list[dict]:
    """Evaluate every controller under every attack and return one row per episode."""
    jobs = [(config, c, a, seeds) for c in controllers for a in attacks]
    if workers <= 1:
        results = [_evaluate_star(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate_star, jobs))
    return [row for rows in results for row in rows]


def save_results(
    rows: list[dict], out_dir: str | Path, config: dict, model_paths: list[str]
) -> Path:
    """Write ``episodes.csv`` and ``provenance.json`` (commit, config, model hashes, versions)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_files": _git("status", "--short").splitlines(),
        "config": config,
        "models_sha256": {
            path: _sha256(Path(path + suffix))
            for path in sorted(model_paths)
            for suffix in (".zip", "_vecnormalize.pkl")
        },
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("stable-baselines3", "torch", "gymnasium", "highspy", "numpy")
        },
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return out_dir


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
