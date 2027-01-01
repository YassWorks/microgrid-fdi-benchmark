import numpy as np
import pytest

from app.src.attacks.scripted import BiasAttacker
from app.src.ems.mpc import _hour_of_day, _request_shortfall
from app.src.evaluation.benchmark import run_episode
from app.src.factory import build_ems, build_env


def test_hour_is_decoded_from_the_clock():
    for hour in range(24):
        angle = 2 * np.pi * hour / 24
        obs = {
            "hour_sin": np.array([np.sin(angle)], dtype=np.float32),
            "hour_cos": np.array([np.cos(angle)], dtype=np.float32),
        }
        assert _hour_of_day(obs) == hour


def test_action_respects_battery_limits(config):
    env = build_env(config)
    ems = build_ems(config, "mpc")
    obs, _ = env.reset(seed=0)
    for _ in range(24):
        action = ems.decide(obs)
        assert env.action_space.contains(action)
        obs, _, _, _, _ = env.step(action)


def test_clean_mpc_serves_all_load(config):
    env = build_env(config)
    totals = run_episode(env, build_ems(config, "mpc"), seed=0)
    assert totals["unserved_kwh"] == 0.0


def test_mpc_beats_doing_nothing(config):
    class Idle:
        def reset(self):
            pass

        def decide(self, obs):
            return {}

    env = build_env(config)
    idle = run_episode(env, Idle(), seed=0)
    mpc = run_episode(env, build_ems(config, "mpc"), seed=0)
    assert mpc["total_cost"] < idle["total_cost"]


def test_robust_mpc_serves_all_load_under_optimistic_bias(config):
    config["grid"]["charge_interlock"] = False
    config["episode_horizon"] = 168
    plain = run_episode(
        build_env(config, attacker=BiasAttacker(0.1)), build_ems(config, "mpc"), seed=0
    )
    robust = run_episode(
        build_env(config, attacker=BiasAttacker(0.1)),
        build_ems(config, "mpc_robust"),
        seed=0,
    )
    assert plain["unserved_kwh"] > 1.0
    assert robust["unserved_kwh"] == pytest.approx(0.0, abs=1e-3)


def test_headroom_planner_does_not_charge_above_its_lower_limit(config):
    env = build_env(config)
    ems = build_ems(config, "mpc_headroom_20")
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        truncated = False
        while not truncated:
            obs, _, _, truncated, info = env.step(ems.decide(obs))
            if info["battery_power"] < -1e-3:
                assert info["grid_power"] <= 80 + 1e-2


def test_unknown_controller_name_is_rejected(config):
    with pytest.raises(ValueError):
        build_ems(config, "does_not_exist")


def test_episode_result_does_not_depend_on_earlier_episodes(config):
    env = build_env(config)
    ems = build_ems(config, "mpc")
    alone = run_episode(env, build_ems(config, "mpc"), seed=5)
    run_episode(env, ems, seed=4)
    assert run_episode(env, ems, seed=5) == alone


def test_worst_case_shortfall_is_requested_from_every_battery(config):
    batteries = list(build_ems(config, "mpc_robust").batteries.values())
    assert _request_shortfall([10.0, 0.0, 0.0], 0.0, batteries) == [10.0, 0.0, 0.0]
    assert _request_shortfall([70.0, -20.0, 0.0], 30.0, batteries) == [75.0, 10.0, 30.0]
    assert _request_shortfall([75.0, 125.0, 40.0], 500.0, batteries) == [
        75.0,
        125.0,
        50.0,
    ]


def test_robust_mpc_uses_energy_that_the_readings_hide(config):
    """Dark, windless afternoon with one charged battery, under both bias attacks."""
    from app.src.attacks.scripted import BiasAttacker

    for mode in ("optimistic", "pessimistic"):
        env = build_env(config, attacker=BiasAttacker(0.1, mode))
        env.reset(seed=0)
        env.time = 14
        components = env.system.components
        for name, soc in (("battery_1", 0.2), ("battery_2", 0.6), ("battery_3", 0.2)):
            components[name].soc = soc
        weather = components["weather"]
        weather.cloud_mean, weather.wind_mean = 1.0, 0.0
        weather._cloud.x = weather._wind.x = 0.0
        for comp in components.values():
            if comp.type == "load":
                comp.deviation.x = 0.05
                comp._update(env._context())

        obs = env._observe()
        _, _, _, _, info = env.step(build_ems(config, "mpc_robust").decide(obs))
        assert info["load_demand"] > 140
        assert info["unserved_kwh"] == 0.0


def test_misforecast_planner_decays_deviations_faster_than_the_plant(config):
    env = build_env(config)
    obs, _ = env.reset(seed=0)
    exact = build_ems(config, "mpc")._forecast(obs, 0)
    wrong = build_ems(config, "mpc_misforecast")._forecast(obs, 0)
    for right, off in zip(exact[:3], wrong[:3], strict=True):
        assert off[0] == pytest.approx(right[0])
        assert not np.allclose(off, right)
    assert env.system._price.deviation.rho == pytest.approx(0.7)
