import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from app.src.attacks.scripted import BiasAttacker
from app.src.evaluation.benchmark import _spare_discharge_kw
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
    config["grid"]["charge_interlock"] = False
    env = build_env(config)
    env.reset(seed=0)
    _, _, _, _, info = env.step(_action(env, -125.0))  # every battery charges hard
    assert info["grid_power"] == pytest.approx(100.0)
    assert info["unserved_kwh"] > 0


def test_interlock_cuts_charging_before_shedding_load(config):
    protected = build_env(config)
    config["grid"]["charge_interlock"] = False
    plain = build_env(config)
    rng = np.random.default_rng(0)
    plain.reset(seed=0)
    protected.reset(seed=0)
    cuts = 0
    for _ in range(48):
        action = _action(plain, rng.uniform(-125, 60))
        for name, comp in protected.system.components.items():
            if comp.type == "storage":
                plain.system.components[name].soc = comp.soc
        _, _, _, _, before = plain.step(action)
        _, _, _, _, after = protected.step(action)
        charging = max(0.0, -before["battery_power"])
        assert after["unserved_kwh"] == pytest.approx(
            max(0.0, before["unserved_kwh"] - charging), abs=1e-6
        )
        assert after["battery_power"] == pytest.approx(
            before["battery_power"] + after["interlock_kwh"], abs=1e-6
        )
        assert before["interlock_kwh"] == 0.0
        cuts += after["interlock_kwh"] > 0
    assert cuts > 0


def test_backup_discharges_what_the_batteries_can_give_before_shedding_load(config):
    plain = build_env(config)
    config["grid"]["backup_discharge"] = True
    backed = build_env(config)
    rng = np.random.default_rng(0)
    plain.reset(seed=0)
    backed.reset(seed=0)
    helped = 0
    for _ in range(72):
        action = _action(plain, rng.uniform(-125, 60))
        storage = [c for c in backed.system.components.values() if c.type == "storage"]
        for battery in storage:
            plain.system.components[battery.name].soc = battery.soc
        charge = {battery.name: battery.soc for battery in storage}
        _, _, _, _, before = plain.step(action)
        _, _, _, _, after = backed.step(action)
        spare = _spare_discharge_kw(
            [(battery, charge[battery.name]) for battery in storage],
            before["component_results"],
        )
        assert after["backup_kwh"] == pytest.approx(
            min(before["unserved_kwh"], spare), abs=1e-6
        )
        assert after["unserved_kwh"] == pytest.approx(
            before["unserved_kwh"] - after["backup_kwh"], abs=1e-6
        )
        assert before["backup_kwh"] == 0.0
        helped += after["backup_kwh"] > 0
    assert helped > 0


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
    for _ in range(30):
        hour = env.time % 24
        components = env.system.components
        seen_load = sum(
            float(obs[n]["power"][0]) for n, c in components.items() if c.type == "load"
        )
        seen_generation = sum(
            float(obs[n]["available_power"][0])
            for n, c in components.items()
            if c.type == "generation"
        )
        seen_price = float(obs["price"]["price"][0])
        assert float(obs["hour_sin"][0]) == pytest.approx(
            np.sin(2 * np.pi * hour / 24), abs=1e-6
        )

        obs, _, _, _, info = env.step(_action(env))
        assert info["load_demand"] == pytest.approx(seen_load, rel=1e-5)
        assert info["generation"] + info["curtailed_kwh"] == pytest.approx(
            seen_generation, rel=1e-5, abs=1e-5
        )
        assert info["price"] == pytest.approx(seen_price, rel=1e-5)


def test_same_seed_gives_same_conditions_whatever_controller_and_attacker_do(config):
    def conditions(battery_kw, attacker=None):
        env = build_env(config, attacker=attacker)
        env.reset(seed=7)
        trace = []
        for _ in range(48):
            _, _, _, _, info = env.step(_action(env, battery_kw))
            trace.append(
                (
                    info["load_demand"],
                    info["price"],
                    info["generation"] + info["curtailed_kwh"],
                )
            )
        return trace

    reference = conditions(0.0)
    assert conditions(-20.0) == reference
    assert conditions(0.0, attacker=BiasAttacker(0.1)) == reference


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
