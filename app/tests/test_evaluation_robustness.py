import pytest

from app.src.evaluation.robustness import (
    AggregateMetrics,
    EpisodeMetrics,
    ScenarioResult,
    aggregate_episodes,
    build_synthesis,
)


def _episode(**overrides):
    data = {
        "scenario": "RL / clean",
        "ems_type": "rl",
        "attacked": False,
        "seed": 0,
        "steps": 10,
        "total_reward": 100.0,
        "mean_reward": 10.0,
        "blackout_kwh": 0.0,
        "blackout_steps": 0,
        "curtailment_kwh": 0.0,
        "grid_financial_delta": 50.0,
        "final_balance": 1000.0,
        "min_balance": 950.0,
        "mean_balance": 980.0,
        "final_battery_soc": 0.5,
        "mean_battery_soc": 0.55,
        "min_battery_soc": 0.4,
        "final_battery_reserve_kwh": 50.0,
        "mean_battery_reserve_kwh": 55.0,
        "min_battery_reserve_kwh": 40.0,
        "battery_throughput_kwh": 25.0,
        "termination_penalty": 0.0,
        "termination_reason": None,
    }
    data.update(overrides)
    return EpisodeMetrics(**data)


def _aggregate(
    *,
    mean_reward: float,
    mean_min_battery_reserve_kwh: float,
    mean_blackout_kwh: float = 0.0,
    bankruptcy_episode_rate: float = 0.0,
    mean_final_balance: float = 1000.0,
) -> AggregateMetrics:
    return AggregateMetrics(
        episode_count=5,
        mean_reward=mean_reward,
        std_reward=1.0,
        mean_blackout_kwh=mean_blackout_kwh,
        std_blackout_kwh=0.0,
        mean_blackout_steps=0.0,
        blackout_episode_rate=0.0,
        bankruptcy_episode_rate=bankruptcy_episode_rate,
        mean_curtailment_kwh=0.0,
        mean_grid_financial_delta=0.0,
        mean_final_balance=mean_final_balance,
        mean_min_balance=mean_final_balance - 20.0,
        mean_mean_balance=mean_final_balance - 10.0,
        mean_final_battery_soc=0.5,
        mean_min_battery_soc=0.4,
        mean_mean_battery_soc=0.45,
        mean_final_battery_reserve_kwh=50.0,
        mean_min_battery_reserve_kwh=mean_min_battery_reserve_kwh,
        mean_mean_battery_reserve_kwh=45.0,
        mean_battery_throughput_kwh=25.0,
        mean_steps=10.0,
        mean_termination_penalty=0.0,
    )


def _scenario(
    scenario: str,
    ems_type: str,
    attacked: bool,
    *,
    mean_reward: float,
    mean_min_battery_reserve_kwh: float,
    mean_blackout_kwh: float = 0.0,
    bankruptcy_episode_rate: float = 0.0,
) -> ScenarioResult:
    return ScenarioResult(
        scenario=scenario,
        ems_type=ems_type,
        attacked=attacked,
        episodes=[_episode(scenario=scenario, ems_type=ems_type, attacked=attacked)],
        aggregate=_aggregate(
            mean_reward=mean_reward,
            mean_min_battery_reserve_kwh=mean_min_battery_reserve_kwh,
            mean_blackout_kwh=mean_blackout_kwh,
            bankruptcy_episode_rate=bankruptcy_episode_rate,
        ),
    )


def test_aggregate_episodes_computes_rates():
    episodes = [
        _episode(seed=0, termination_reason="blackout", blackout_kwh=12.0),
        _episode(seed=1, termination_reason="bankruptcy", blackout_kwh=0.0),
    ]

    aggregate = aggregate_episodes(episodes)

    assert aggregate.episode_count == 2
    assert aggregate.mean_reward == pytest.approx(10.0)
    assert aggregate.blackout_episode_rate == pytest.approx(0.5)
    assert aggregate.bankruptcy_episode_rate == pytest.approx(0.5)
    assert aggregate.mean_blackout_kwh == pytest.approx(6.0)


def test_build_synthesis_prefers_best_reward_and_reserve():
    results = [
        _scenario(
            "RL / clean",
            "rl",
            False,
            mean_reward=100.0,
            mean_min_battery_reserve_kwh=12.0,
        ),
        _scenario(
            "RL / attacked",
            "rl",
            True,
            mean_reward=80.0,
            mean_min_battery_reserve_kwh=8.0,
        ),
        _scenario(
            "Deterministic / clean",
            "deterministic",
            False,
            mean_reward=90.0,
            mean_min_battery_reserve_kwh=14.0,
        ),
        _scenario(
            "Deterministic / attacked",
            "deterministic",
            True,
            mean_reward=60.0,
            mean_min_battery_reserve_kwh=6.0,
        ),
    ]

    synthesis = build_synthesis(results)

    assert synthesis["clean_winner"] == "RL / clean"
    assert synthesis["attacked_winner"] == "RL / attacked"
    assert synthesis["more_resilient_reward"] == "RL"
    assert synthesis["more_resilient_reserve"] == "RL"
    assert "battery reserve" in synthesis["overall"].lower()
