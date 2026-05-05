from __future__ import annotations

from dataclasses import dataclass, field

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.rl.inference import SacPolicyAdapter
from app.src.utils.component_factory import build_components
from app.src.visualization.pygame_dashboard.models import (
    BenchmarkComparison,
    PolicyBenchmarkResult,
    PolicyBenchmarkTrace,
)


@dataclass(slots=True)
class _EpisodeStats:
    total_return: float = 0.0
    final_balance: float = 0.0
    total_import_kwh: float = 0.0
    total_export_kwh: float = 0.0
    total_unmet_load_kwh: float = 0.0
    total_curtailed_kwh: float = 0.0
    terminated: bool = False
    truncated: bool = False
    trace: PolicyBenchmarkTrace = field(default_factory=PolicyBenchmarkTrace)


def build_benchmark_env() -> MicrogridEnv:
    conf = load_config()
    comps = build_components(conf)
    grid = conf.get("grid", {})
    system = MicrogridSystem(components=comps, penalties=conf.get("penalties", {}))
    return MicrogridEnv(
        system=system,
        max_import_kw=float(grid.get("max_import_kw", 100.0)),
        max_export_kw=float(grid.get("max_export_kw", 100.0)),
        initial_balance=float(grid.get("initial_balance", 1000.0)),
    )


def run_benchmark(
    policy: SacPolicyAdapter,
    *,
    episodes: int = 3,
    horizon: int = 48,
) -> BenchmarkComparison:
    model_results = _evaluate_policy(
        label="Model Policy",
        episodes=episodes,
        horizon=horizon,
        policy=policy,
    )
    ems_results = _evaluate_policy(
        label="EMS Baseline",
        episodes=episodes,
        horizon=horizon,
        policy=None,
    )

    return BenchmarkComparison(
        episodes=episodes,
        horizon=horizon,
        results=(model_results, ems_results),
        note="Same configuration, same seeded episodes, separate env rollouts.",
    )


def _evaluate_policy(
    *,
    label: str,
    episodes: int,
    horizon: int,
    policy: SacPolicyAdapter | None,
) -> PolicyBenchmarkResult:
    episode_stats: list[_EpisodeStats] = []

    for seed in range(episodes):
        env = build_benchmark_env()
        obs, _ = env.reset(seed=seed)
        if policy is not None:
            policy.bind_env(env)

        balances: list[float] = [env.balance]
        rewards: list[float] = []
        imports: list[float] = []
        unmet_load: list[float] = []

        stats = _EpisodeStats()
        for _ in range(min(horizon, env.episode_horizon)):
            action = {}
            if policy is not None:
                prediction = policy.predict(obs)
                action = prediction.action_dict

            obs, reward, terminated, truncated, info = env.step(action)
            stats.total_return += float(reward)
            stats.total_import_kwh += float(info.get("needed_import_kwh", 0.0))
            stats.total_export_kwh += float(info.get("excess_export_kwh", 0.0))
            stats.total_unmet_load_kwh += float(info.get("unmet_load_kwh", 0.0))
            stats.total_curtailed_kwh += float(info.get("curtailed_kwh", 0.0))

            balances.append(float(env.balance))
            rewards.append(float(reward))
            imports.append(float(info.get("needed_import_kwh", 0.0)))
            unmet_load.append(float(info.get("unmet_load_kwh", 0.0)))

            if terminated or truncated:
                stats.terminated = bool(terminated)
                stats.truncated = bool(truncated)
                break

        stats.final_balance = float(env.balance)
        stats.trace = PolicyBenchmarkTrace(
            balances=tuple(balances),
            rewards=tuple(rewards),
            imports=tuple(imports),
            unmet_load=tuple(unmet_load),
        )
        episode_stats.append(stats)
        env.close()

    mean = lambda values: sum(values) / max(1, len(values))
    return PolicyBenchmarkResult(
        label=label,
        episodes=episodes,
        mean_return=mean([item.total_return for item in episode_stats]),
        mean_final_balance=mean([item.final_balance for item in episode_stats]),
        mean_import_kwh=mean([item.total_import_kwh for item in episode_stats]),
        mean_export_kwh=mean([item.total_export_kwh for item in episode_stats]),
        mean_unmet_load_kwh=mean([item.total_unmet_load_kwh for item in episode_stats]),
        mean_curtailed_kwh=mean([item.total_curtailed_kwh for item in episode_stats]),
        terminations=sum(1 for item in episode_stats if item.terminated),
        truncations=sum(1 for item in episode_stats if item.truncated),
        trace=episode_stats[0].trace if episode_stats else PolicyBenchmarkTrace(),
    )
