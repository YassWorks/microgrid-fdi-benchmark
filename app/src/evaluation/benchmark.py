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
    "avoidable_unserved_kwh",
    "loss_of_load_hours",
    "total_cost",
    "energy_cost",
    "grid_fee",
    "battery_wear",
    "import_kwh",
    "export_kwh",
    "curtailed_kwh",
    "spilled_kwh",
    "interlock_kwh",
    "backup_kwh",
    "battery_throughput_kwh",
    "load_kwh",
    "mean_soc",
]

# Paths whose content decides what an evaluation run produces.
CODE_PATHS = [
    "app/src",
    "app/scripts/evaluate.py",
    "config.yml",
    "pyproject.toml",
    "uv.lock",
]

# Unserved energy below this many kWh in an hour is rounding, not a loss-of-load hour.
LOSS_OF_LOAD_THRESHOLD_KWH = 1e-3


def _spare_discharge_kw(batteries: list, results: dict) -> float:
    """Extra power the batteries could have delivered this hour, given their charge before the step."""
    spare = 0.0
    for battery, soc in batteries:
        deliverable = min(
            battery.max_discharge_kw,
            max(0.0, soc - battery.min_discharge_soc)
            * battery.capacity_kwh
            * battery.efficiency,
        )
        spare += max(0.0, deliverable - results[battery.name]["power"])
    return spare


def run_episode(env, ems, seed: int) -> dict:
    """
    Run one episode and return its totals.

    ``avoidable_unserved_kwh`` is the part of the unserved energy that the
    batteries could have covered in the same hour with other setpoints.
    ``mean_soc`` is the capacity-weighted state of charge averaged over hours.
    """
    obs, _ = env.reset(seed=seed)
    ems.reset()

    storage = [c for c in env.system.components.values() if c.type == "storage"]
    capacity = sum(c.capacity_kwh for c in storage)
    totals = dict.fromkeys(EPISODE_FIELDS[4:], 0.0)
    truncated = False
    while not truncated:
        batteries = [(c, c.soc) for c in storage]
        totals["mean_soc"] += (
            sum(c.capacity_kwh * soc for c, soc in batteries) / capacity
        )
        obs, _, _, truncated, info = env.step(ems.decide(obs))
        totals["hours"] += 1
        totals["operating_cost"] += info["operating_cost"]
        totals["unserved_kwh"] += info["unserved_kwh"]
        totals["avoidable_unserved_kwh"] += min(
            info["unserved_kwh"],
            _spare_discharge_kw(batteries, info["component_results"]),
        )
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
        totals["interlock_kwh"] += info["interlock_kwh"]
        totals["backup_kwh"] += info["backup_kwh"]
        totals["load_kwh"] += info["load_demand"]
        totals["battery_throughput_kwh"] += info["battery_throughput_kwh"]
    totals["mean_soc"] /= totals["hours"]
    return totals


def attack_epsilon(attack: dict) -> float:
    spec = attack.get("spec")
    return spec["epsilon"] if spec else 0.0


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
            "epsilon": attack_epsilon(attack),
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
    skip: frozenset = frozenset(),
) -> list[dict]:
    """
    Evaluate every controller under every attack and return one row per episode.

    ``skip`` holds the ``(controller, attack name, epsilon)`` scenarios to leave out.
    """
    jobs = [
        (config, c, a, seeds)
        for c in controllers
        for a in attacks
        if (c, a["name"], attack_epsilon(a)) not in skip
    ]
    if workers <= 1:
        results = [_evaluate_star(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate_star, jobs))
    return [row for rows in results for row in rows]


def load_results(out_dir: str | Path) -> tuple[list[dict], dict]:
    """Rows and provenance of a saved run. Row values are strings."""
    out_dir = Path(out_dir)
    with open(out_dir / "episodes.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(out_dir / "provenance.json", encoding="utf-8") as f:
        return rows, json.load(f)


def code_changed_since(commit: str) -> bool:
    """True when code, config or dependencies differ from ``commit``, uncommitted changes included."""
    result = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", *CODE_PATHS], check=False
    )
    return result.returncode != 0


def save_results(
    rows: list[dict],
    out_dir: str | Path,
    config: dict,
    model_paths: list[str],
    previous: dict | None = None,
) -> Path:
    """
    Write ``episodes.csv`` and ``provenance.json`` (commit, config, model hashes, versions).

    ``previous`` is the provenance of a saved run that ``rows`` extend. Its
    model hashes and run records are carried over.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_files": _git("status", "--short", "--", *CODE_PATHS).splitlines(),
        "config": config,
        "models_sha256": {
            path + suffix: _sha256(Path(path + suffix))
            for path in sorted(model_paths)
            for suffix in (".zip", "_vecnormalize.pkl")
        },
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("stable-baselines3", "torch", "gymnasium", "highspy", "numpy")
        },
    }
    if previous:
        _carry_over(previous, provenance)
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    return out_dir


def _carry_over(previous: dict, provenance: dict) -> None:
    for path, digest in previous["models_sha256"].items():
        if provenance["models_sha256"].setdefault(path, digest) != digest:
            raise ValueError(f"{path} changed since the saved run")
    run_fields = ("generated_at", "command", "git_commit", "git_dirty_files")
    provenance["earlier_runs"] = [
        *previous.get("earlier_runs", []),
        {field: previous[field] for field in run_fields},
    ]
    for controller, spec in previous["config"]["controllers"].items():
        provenance["config"]["controllers"].setdefault(controller, spec)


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
