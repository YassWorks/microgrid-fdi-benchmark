from __future__ import annotations

import copy
import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.src.utils.component_factory import build_attacker, build_ems, build_env


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=0))


def _scenario_label(ems_type: str, attacked: bool) -> str:
    display = "RL" if ems_type.lower() == "rl" else "Deterministic"
    return f"{display} / {'attacked' if attacked else 'clean'}"


def _battery_step_metrics(info: dict[str, Any]) -> tuple[float, float, float]:
    component_results = info.get("component_results", {})
    total_capacity_kwh = 0.0
    total_soc_energy_kwh = 0.0
    total_reserve_kwh = 0.0
    min_soc = None

    for result in component_results.values():
        if not isinstance(result, dict) or "soc" not in result:
            continue

        soc = _as_float(result.get("soc", 0.0))
        lower_soc = _as_float(result.get("min_discharge_soc", 0.0))
        capacity_kwh = max(_as_float(result.get("capacity_kwh", 0.0)), 0.0)
        if capacity_kwh <= 0.0:
            continue

        reserve_kwh = max(0.0, (soc - lower_soc) * capacity_kwh)
        total_reserve_kwh += reserve_kwh
        total_soc_energy_kwh += soc * capacity_kwh
        total_capacity_kwh += capacity_kwh
        min_soc = soc if min_soc is None else min(min_soc, soc)

    mean_soc = (
        total_soc_energy_kwh / total_capacity_kwh if total_capacity_kwh > 0 else 0.0
    )
    return total_reserve_kwh, mean_soc, 0.0 if min_soc is None else float(min_soc)


@dataclass(slots=True)
class EpisodeMetrics:
    scenario: str
    ems_type: str
    attacked: bool
    seed: int
    steps: int
    total_reward: float
    mean_reward: float
    blackout_kwh: float
    blackout_steps: int
    curtailment_kwh: float
    grid_financial_delta: float
    final_balance: float
    min_balance: float
    mean_balance: float
    final_battery_soc: float
    mean_battery_soc: float
    min_battery_soc: float
    final_battery_reserve_kwh: float
    mean_battery_reserve_kwh: float
    min_battery_reserve_kwh: float
    battery_throughput_kwh: float
    termination_penalty: float
    termination_reason: str | None


@dataclass(slots=True)
class AggregateMetrics:
    episode_count: int
    mean_reward: float
    std_reward: float
    mean_blackout_kwh: float
    std_blackout_kwh: float
    mean_blackout_steps: float
    blackout_episode_rate: float
    bankruptcy_episode_rate: float
    mean_curtailment_kwh: float
    mean_grid_financial_delta: float
    mean_final_balance: float
    mean_min_balance: float
    mean_mean_balance: float
    mean_final_battery_soc: float
    mean_min_battery_soc: float
    mean_mean_battery_soc: float
    mean_final_battery_reserve_kwh: float
    mean_min_battery_reserve_kwh: float
    mean_mean_battery_reserve_kwh: float
    mean_battery_throughput_kwh: float
    mean_steps: float
    mean_termination_penalty: float


@dataclass(slots=True)
class ScenarioResult:
    scenario: str
    ems_type: str
    attacked: bool
    episodes: list[EpisodeMetrics]
    aggregate: AggregateMetrics


@dataclass(slots=True)
class EvaluationReport:
    generated_at: str
    config_path: str | None
    seeds: list[int]
    scenarios: list[ScenarioResult]
    synthesis: dict[str, Any]


def run_episode(
    env,
    ems,
    *,
    seed: int,
    scenario: str,
    ems_type: str,
    attacked: bool,
) -> EpisodeMetrics:
    observation, _ = env.reset(seed=seed)
    if hasattr(ems, "reset"):
        ems.reset()

    total_reward = 0.0
    blackout_kwh = 0.0
    blackout_steps = 0
    curtailment_kwh = 0.0
    grid_financial_delta = 0.0
    termination_penalty = 0.0
    battery_throughput_kwh = 0.0

    balances: list[float] = []
    battery_reserves: list[float] = []
    battery_socs: list[float] = []
    termination_reason: str | None = None
    steps = 0

    while True:
        action = ems.decide(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        steps += 1

        total_reward += float(reward)
        blackout = _as_float(info.get("blackout", 0.0))
        blackout_kwh += blackout
        blackout_steps += int(blackout > 0.0)
        curtailment_kwh += _as_float(info.get("curtailed_kwh", 0.0))
        grid_financial_delta += _as_float(info.get("grid_financial_delta", 0.0))
        termination_penalty += _as_float(info.get("termination_penalty", 0.0))
        battery_throughput_kwh += abs(_as_float(info.get("battery_power", 0.0)))

        balance = _as_float(info.get("balance", getattr(env, "balance", 0.0)))
        balances.append(balance)

        reserve_kwh, mean_soc, min_soc = _battery_step_metrics(info)
        battery_reserves.append(reserve_kwh)
        battery_socs.append(mean_soc)
        _ = min_soc  # reserved for future extension; keeps the helper symmetric.

        if terminated or truncated:
            termination_reason = info.get("termination_reason")
            break

    final_balance = balances[-1] if balances else 0.0
    min_balance = min(balances) if balances else 0.0
    mean_balance = _mean(balances)
    final_battery_reserve_kwh = battery_reserves[-1] if battery_reserves else 0.0
    mean_battery_reserve_kwh = _mean(battery_reserves)
    min_battery_reserve_kwh = min(battery_reserves) if battery_reserves else 0.0
    final_battery_soc = battery_socs[-1] if battery_socs else 0.0
    mean_battery_soc = _mean(battery_socs)
    min_battery_soc = min(battery_socs) if battery_socs else 0.0

    return EpisodeMetrics(
        scenario=scenario,
        ems_type=ems_type,
        attacked=attacked,
        seed=seed,
        steps=steps,
        total_reward=total_reward,
        mean_reward=total_reward / max(steps, 1),
        blackout_kwh=blackout_kwh,
        blackout_steps=blackout_steps,
        curtailment_kwh=curtailment_kwh,
        grid_financial_delta=grid_financial_delta,
        final_balance=final_balance,
        min_balance=min_balance,
        mean_balance=mean_balance,
        final_battery_soc=final_battery_soc,
        mean_battery_soc=mean_battery_soc,
        min_battery_soc=min_battery_soc,
        final_battery_reserve_kwh=final_battery_reserve_kwh,
        mean_battery_reserve_kwh=mean_battery_reserve_kwh,
        min_battery_reserve_kwh=min_battery_reserve_kwh,
        battery_throughput_kwh=battery_throughput_kwh,
        termination_penalty=termination_penalty,
        termination_reason=termination_reason,
    )


def aggregate_episodes(episodes: Sequence[EpisodeMetrics]) -> AggregateMetrics:
    if not episodes:
        raise ValueError("Cannot aggregate an empty episode list.")

    reward_values = [episode.mean_reward for episode in episodes]
    blackout_values = [episode.blackout_kwh for episode in episodes]
    blackout_steps_values = [episode.blackout_steps for episode in episodes]
    curtailment_values = [episode.curtailment_kwh for episode in episodes]
    grid_financial_values = [episode.grid_financial_delta for episode in episodes]
    final_balance_values = [episode.final_balance for episode in episodes]
    min_balance_values = [episode.min_balance for episode in episodes]
    mean_balance_values = [episode.mean_balance for episode in episodes]
    final_soc_values = [episode.final_battery_soc for episode in episodes]
    min_soc_values = [episode.min_battery_soc for episode in episodes]
    mean_soc_values = [episode.mean_battery_soc for episode in episodes]
    final_reserve_values = [episode.final_battery_reserve_kwh for episode in episodes]
    min_reserve_values = [episode.min_battery_reserve_kwh for episode in episodes]
    mean_reserve_values = [episode.mean_battery_reserve_kwh for episode in episodes]
    throughput_values = [episode.battery_throughput_kwh for episode in episodes]
    steps_values = [episode.steps for episode in episodes]
    termination_penalty_values = [episode.termination_penalty for episode in episodes]

    blackout_episode_rate = sum(
        1 for episode in episodes if episode.termination_reason == "blackout"
    ) / len(episodes)
    bankruptcy_episode_rate = sum(
        1 for episode in episodes if episode.termination_reason == "bankruptcy"
    ) / len(episodes)

    return AggregateMetrics(
        episode_count=len(episodes),
        mean_reward=_mean(reward_values),
        std_reward=_std(reward_values),
        mean_blackout_kwh=_mean(blackout_values),
        std_blackout_kwh=_std(blackout_values),
        mean_blackout_steps=_mean(blackout_steps_values),
        blackout_episode_rate=blackout_episode_rate,
        bankruptcy_episode_rate=bankruptcy_episode_rate,
        mean_curtailment_kwh=_mean(curtailment_values),
        mean_grid_financial_delta=_mean(grid_financial_values),
        mean_final_balance=_mean(final_balance_values),
        mean_min_balance=_mean(min_balance_values),
        mean_mean_balance=_mean(mean_balance_values),
        mean_final_battery_soc=_mean(final_soc_values),
        mean_min_battery_soc=_mean(min_soc_values),
        mean_mean_battery_soc=_mean(mean_soc_values),
        mean_final_battery_reserve_kwh=_mean(final_reserve_values),
        mean_min_battery_reserve_kwh=_mean(min_reserve_values),
        mean_mean_battery_reserve_kwh=_mean(mean_reserve_values),
        mean_battery_throughput_kwh=_mean(throughput_values),
        mean_steps=_mean(steps_values),
        mean_termination_penalty=_mean(termination_penalty_values),
    )


def evaluate_scenario(
    base_config: dict[str, Any],
    *,
    ems_type: str,
    attacked: bool,
    seeds: Sequence[int],
) -> ScenarioResult:
    if not seeds:
        raise ValueError("At least one seed is required for evaluation.")

    config = copy.deepcopy(base_config)
    config.setdefault("ems", {})
    config["ems"]["type"] = ems_type

    scenario = _scenario_label(ems_type, attacked)
    attacker = None
    if attacked:
        attacker_config = copy.deepcopy(base_config)
        attacker_config.setdefault("attacker", {})["enabled"] = True
        attacker = build_attacker(attacker_config)
    if attacked and attacker is None:
        raise RuntimeError(
            f"Scenario '{scenario}' requested attacks, but the attacker is disabled "
            "or could not be built from the current configuration."
        )

    env = build_env(config, attacker=attacker)
    ems = build_ems(config)

    if hasattr(ems, "bind_env"):
        ems.bind_env(env)

    episodes: list[EpisodeMetrics] = []
    try:
        for seed in seeds:
            episodes.append(
                run_episode(
                    env,
                    ems,
                    seed=seed,
                    scenario=scenario,
                    ems_type=ems_type,
                    attacked=attacked,
                )
            )
    finally:
        env.close()

    aggregate = aggregate_episodes(episodes)
    return ScenarioResult(
        scenario=scenario,
        ems_type=ems_type,
        attacked=attacked,
        episodes=episodes,
        aggregate=aggregate,
    )


def build_synthesis(results: Sequence[ScenarioResult]) -> dict[str, Any]:
    by_key = {(result.ems_type.lower(), result.attacked): result for result in results}
    required_keys = {
        ("rl", False),
        ("rl", True),
        ("deterministic", False),
        ("deterministic", True),
    }
    missing = sorted(required_keys - set(by_key))
    if missing:
        raise ValueError(
            "Missing scenarios for synthesis: "
            + ", ".join(f"{ems_type}/{attacked}" for ems_type, attacked in missing)
        )

    rl_clean = by_key[("rl", False)]
    rl_attacked = by_key[("rl", True)]
    det_clean = by_key[("deterministic", False)]
    det_attacked = by_key[("deterministic", True)]

    def choose_winner(left: ScenarioResult, right: ScenarioResult) -> ScenarioResult:
        return (
            left if left.aggregate.mean_reward >= right.aggregate.mean_reward else right
        )

    clean_winner = choose_winner(rl_clean, det_clean)
    attacked_winner = choose_winner(rl_attacked, det_attacked)

    reward_drop = {
        "rl": rl_attacked.aggregate.mean_reward - rl_clean.aggregate.mean_reward,
        "deterministic": det_attacked.aggregate.mean_reward
        - det_clean.aggregate.mean_reward,
    }
    blackout_delta = {
        "rl": rl_attacked.aggregate.mean_blackout_kwh
        - rl_clean.aggregate.mean_blackout_kwh,
        "deterministic": det_attacked.aggregate.mean_blackout_kwh
        - det_clean.aggregate.mean_blackout_kwh,
    }
    reserve_delta = {
        "rl": rl_attacked.aggregate.mean_min_battery_reserve_kwh
        - rl_clean.aggregate.mean_min_battery_reserve_kwh,
        "deterministic": det_attacked.aggregate.mean_min_battery_reserve_kwh
        - det_clean.aggregate.mean_min_battery_reserve_kwh,
    }
    bankruptcy_delta = {
        "rl": rl_attacked.aggregate.bankruptcy_episode_rate
        - rl_clean.aggregate.bankruptcy_episode_rate,
        "deterministic": det_attacked.aggregate.bankruptcy_episode_rate
        - det_clean.aggregate.bankruptcy_episode_rate,
    }

    more_resilient_reward = (
        "RL" if reward_drop["rl"] >= reward_drop["deterministic"] else "Deterministic"
    )
    more_resilient_reserve = (
        "RL"
        if reserve_delta["rl"] >= reserve_delta["deterministic"]
        else "Deterministic"
    )

    reserve_statement = (
        "RL keeps more reserve under attack."
        if rl_attacked.aggregate.mean_min_battery_reserve_kwh
        >= det_attacked.aggregate.mean_min_battery_reserve_kwh
        else "Deterministic keeps more reserve under attack."
    )

    if more_resilient_reward == "RL" and more_resilient_reserve == "RL":
        overall = (
            "RL is more robust overall: it loses less reward under attack "
            "and preserves battery reserve better."
        )
    elif more_resilient_reward == "RL":
        overall = (
            "RL is more robust on reward, but the deterministic EMS still "
            "keeps a better battery reserve profile."
        )
    elif more_resilient_reserve == "RL":
        overall = (
            "Deterministic is more stable on reward, but RL is better at "
            "preserving battery reserve under attack."
        )
    else:
        overall = (
            "Deterministic is stronger both on reward retention and battery reserve "
            "preservation under attack."
        )

    return {
        "clean_winner": clean_winner.scenario,
        "attacked_winner": attacked_winner.scenario,
        "reward_drop": reward_drop,
        "blackout_delta": blackout_delta,
        "reserve_delta": reserve_delta,
        "bankruptcy_delta": bankruptcy_delta,
        "more_resilient_reward": more_resilient_reward,
        "more_resilient_reserve": more_resilient_reserve,
        "reserve_statement": reserve_statement,
        "overall": overall,
        "lines": [
            f"Clean winner: {clean_winner.scenario} with mean reward {clean_winner.aggregate.mean_reward:.2f}.",
            f"Attacked winner: {attacked_winner.scenario} with mean reward {attacked_winner.aggregate.mean_reward:.2f}.",
            (
                f"Reward drop under attack: RL {reward_drop['rl']:+.2f} vs "
                f"Deterministic {reward_drop['deterministic']:+.2f}."
            ),
            (
                f"Battery reserve drop under attack: RL {reserve_delta['rl']:+.2f} kWh vs "
                f"Deterministic {reserve_delta['deterministic']:+.2f} kWh."
            ),
            reserve_statement,
            overall,
        ],
    }


def run_full_evaluation(
    base_config: dict[str, Any],
    *,
    seeds: Sequence[int],
    config_path: str | None = None,
) -> EvaluationReport:
    scenarios = [
        evaluate_scenario(base_config, ems_type="rl", attacked=False, seeds=seeds),
        evaluate_scenario(base_config, ems_type="rl", attacked=True, seeds=seeds),
        evaluate_scenario(
            base_config, ems_type="deterministic", attacked=False, seeds=seeds
        ),
        evaluate_scenario(
            base_config, ems_type="deterministic", attacked=True, seeds=seeds
        ),
    ]
    synthesis = build_synthesis(scenarios)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    return EvaluationReport(
        generated_at=generated_at,
        config_path=config_path,
        seeds=list(seeds),
        scenarios=scenarios,
        synthesis=synthesis,
    )


def report_to_dict(report: EvaluationReport) -> dict[str, Any]:
    return asdict(report)


def save_report(
    report: EvaluationReport,
    output_dir: str | Path,
    *,
    run_name: str,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    report_dict = report_to_dict(report)
    json_path = output_path / f"{run_name}.json"
    episodes_path = output_path / f"{run_name}_episodes.csv"
    aggregates_path = output_path / f"{run_name}_aggregates.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report_dict, handle, indent=2, ensure_ascii=False)

    with episodes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "ems_type",
                "attacked",
                "seed",
                "steps",
                "total_reward",
                "mean_reward",
                "blackout_kwh",
                "blackout_steps",
                "curtailment_kwh",
                "grid_financial_delta",
                "final_balance",
                "min_balance",
                "mean_balance",
                "final_battery_soc",
                "mean_battery_soc",
                "min_battery_soc",
                "final_battery_reserve_kwh",
                "mean_battery_reserve_kwh",
                "min_battery_reserve_kwh",
                "battery_throughput_kwh",
                "termination_penalty",
                "termination_reason",
            ],
        )
        writer.writeheader()
        for scenario in report.scenarios:
            for episode in scenario.episodes:
                row = asdict(episode)
                writer.writerow(row)

    with aggregates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "ems_type",
                "attacked",
                "episode_count",
                "mean_reward",
                "std_reward",
                "mean_blackout_kwh",
                "std_blackout_kwh",
                "mean_blackout_steps",
                "blackout_episode_rate",
                "bankruptcy_episode_rate",
                "mean_curtailment_kwh",
                "mean_grid_financial_delta",
                "mean_final_balance",
                "mean_min_balance",
                "mean_mean_balance",
                "mean_final_battery_soc",
                "mean_min_battery_soc",
                "mean_mean_battery_soc",
                "mean_final_battery_reserve_kwh",
                "mean_min_battery_reserve_kwh",
                "mean_mean_battery_reserve_kwh",
                "mean_battery_throughput_kwh",
                "mean_steps",
                "mean_termination_penalty",
            ],
        )
        writer.writeheader()
        for scenario in report.scenarios:
            row = asdict(scenario.aggregate)
            row.update(
                {
                    "scenario": scenario.scenario,
                    "ems_type": scenario.ems_type,
                    "attacked": scenario.attacked,
                }
            )
            writer.writerow(row)

    return {
        "json": json_path,
        "episodes_csv": episodes_path,
        "aggregates_csv": aggregates_path,
    }


def format_scenario_table(report: EvaluationReport) -> str:
    headers = [
        "Scenario",
        "Mean reward",
        "Reward std",
        "Blackout kWh",
        "Curtailment kWh",
        "Min reserve kWh",
        "Final balance",
        "Bankruptcy rate",
    ]
    rows = []
    for scenario in report.scenarios:
        aggregate = scenario.aggregate
        rows.append(
            [
                scenario.scenario,
                f"{aggregate.mean_reward:.2f}",
                f"{aggregate.std_reward:.2f}",
                f"{aggregate.mean_blackout_kwh:.2f}",
                f"{aggregate.mean_curtailment_kwh:.2f}",
                f"{aggregate.mean_min_battery_reserve_kwh:.2f}",
                f"{aggregate.mean_final_balance:.2f}",
                f"{aggregate.bankruptcy_episode_rate:.0%}",
            ]
        )
    return _format_table(headers, rows)


def format_impact_table(report: EvaluationReport) -> str:
    by_key = {
        (scenario.ems_type.lower(), scenario.attacked): scenario
        for scenario in report.scenarios
    }
    rows = []
    for ems_key, label in (("rl", "RL"), ("deterministic", "Deterministic")):
        clean = by_key[(ems_key, False)].aggregate
        attacked = by_key[(ems_key, True)].aggregate
        rows.append(
            [
                label,
                f"{attacked.mean_reward - clean.mean_reward:+.2f}",
                f"{attacked.mean_blackout_kwh - clean.mean_blackout_kwh:+.2f}",
                f"{attacked.mean_min_battery_reserve_kwh - clean.mean_min_battery_reserve_kwh:+.2f}",
                f"{attacked.bankruptcy_episode_rate - clean.bankruptcy_episode_rate:+.0%}",
                f"{attacked.mean_final_balance - clean.mean_final_balance:+.2f}",
            ]
        )
    headers = [
        "Controller",
        "Reward delta",
        "Blackout delta",
        "Reserve delta",
        "Bankruptcy delta",
        "Final balance delta",
    ]
    return _format_table(headers, rows)


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))

    def format_row(row: Sequence[str]) -> str:
        return " | ".join(
            str(cell).ljust(widths[index]) for index, cell in enumerate(row)
        )

    separator = "-+-".join("-" * width for width in widths)
    lines = [format_row(headers), separator]
    lines.extend(format_row(row) for row in rows)
    return "\n".join(lines)


def print_report(report: EvaluationReport) -> None:
    print()
    print("=== Scenario aggregates ===")
    print(format_scenario_table(report))
    print()
    print("=== Attack impact (attacked - clean) ===")
    print(format_impact_table(report))
    print()
    print("=== Synthesis ===")
    for line in report.synthesis["lines"]:
        print(f"- {line}")
    print()
