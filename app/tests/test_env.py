import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from app.src.attacks.scripted import BiasAttacker
from app.src.factory import build_env


def _action(env, battery_kw=0.0):
    return {
        name: {"p_set": np.array([battery_kw], dtype=np.float32)}
        for name, comp in env.system.components.items()
        if comp.type == "storage"
    }


def test_env_passes_gymnasium_checker(config):
    check_env(build_env(config), skip_render_check=True)


def test_power_balance_closes_every_hour(config):
    env = build_env(config)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(48):
        _, _, _, _, info = env.step(_action(env, rng.uniform(-125, 125)))
        supply = (
            info["generation"]
            + info["battery_power"]
            + info["grid_power"]
            + info["unserved_kwh"]
            - info["spilled_kwh"]
        )
        assert supply == pytest.approx(info["load_demand"], abs=1e-6)
        assert -100 - 1e-9 <= info["grid_power"] <= 100 + 1e-9


def test_reward_is_minus_the_cost_formula(config):
    env = build_env(config)
    env.reset(seed=1)
    _, reward, _, _, info = env.step(_action(env, -40.0))
    costs = config["costs"]
    expected = (
        info["price"] * info["grid_power"]
        + costs["grid_fee_per_kwh"] * abs(info["grid_power"])
        + costs["battery_wear_per_kwh"] * info["battery_throughput_kwh"]
        + costs["value_of_lost_load_per_kwh"] * info["unserved_kwh"]
    )
    assert reward == pytest.approx(-expected)


def test_deficit_beyond_import_limit_is_unserved(config):
    env = build_env(config)
    env.reset(seed=0)
    _, _, _, _, info = env.step(_action(env, -125.0))  # every battery charges hard
    assert info["grid_power"] == pytest.approx(100.0)
    assert info["unserved_kwh"] > 0


def test_surplus_beyond_export_limit_is_curtailed(config):
    env = build_env(config)
    env.reset(seed=0)
    while env.time % 24 != 12:
        env.step(_action(env))
    _, _, _, _, info = env.step(_action(env, 125.0))  # discharge into a sunny noon
    assert info["grid_power"] == pytest.approx(-100.0)
    assert info["curtailed_kwh"] > 0
    assert info["unserved_kwh"] == 0


def test_observation_shows_the_hour_that_is_dispatched_next(config):
    env = build_env(config)
    obs, _ = env.reset(seed=2)
    for _ in range(10):
        seen_load = sum(
            float(obs[name]["power"][0])
            for name, comp in env.system.components.items()
            if comp.type == "load"
        )
        obs, _, _, _, info = env.step(_action(env))
        assert info["load_demand"] == pytest.approx(seen_load, rel=1e-5)


def test_same_seed_gives_same_weather_whatever_the_controller_does(config):
    def loads(battery_kw):
        env = build_env(config)
        env.reset(seed=7)
        return [env.step(_action(env, battery_kw))[4]["load_demand"] for _ in range(48)]

    assert loads(0.0) == loads(60.0)


def test_episode_only_ends_by_truncation(config):
    env = build_env(config)
    env.reset(seed=0)
    for hour in range(48):
        _, _, terminated, truncated, _ = env.step(_action(env, -125.0))
        assert not terminated
        assert truncated == (hour == 47)


def test_attacker_changes_what_the_ems_sees_not_the_plant(config):
    clean = build_env(config)
    attacked = build_env(config, attacker=BiasAttacker(0.1))
    clean_obs, _ = clean.reset(seed=4)
    attacked_obs, _ = attacked.reset(seed=4)

    assert float(attacked_obs["load_1"]["power"][0]) == pytest.approx(
        0.9 * float(clean_obs["load_1"]["power"][0]), rel=1e-5
    )
    assert attacked_obs["hour_sin"] == clean_obs["hour_sin"]
    np.testing.assert_allclose(attacked.true_observation, clean.true_observation)

    _, _, _, _, clean_info = clean.step(_action(clean))
    _, _, _, _, attacked_info = attacked.step(_action(attacked))
    assert attacked_info["load_demand"] == clean_info["load_demand"]
