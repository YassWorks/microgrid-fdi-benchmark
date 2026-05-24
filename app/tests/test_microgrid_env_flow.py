import pytest
import numpy as np

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


def _val(arr):
    return arr.item() if isinstance(arr, np.ndarray) else float(arr)


@pytest.fixture
def env() -> MicrogridEnv:
    conf = load_config()
    comps = build_components(conf)
    system = MicrogridSystem(components=comps, penalties=conf.get("penalties", {}))
    return MicrogridEnv(system=system)


def test_step_has_expected_contract_keys(env):
    env.reset()

    obs, reward, terminated, truncated, info = env.step({})

    expected_info_keys = {
        "generation",
        "load_demand",
        "allocated",
        "curtailed_kwh",
        "unmet_load_kwh",
        "needed_import_kwh",
        "excess_export_kwh",
        "import_cost",
        "export_revenue",
        "grid_financial_delta",
        "curtailment_penalty",
        "load_shedding_penalty",
        "observation",
        "reward",
    }

    assert expected_info_keys.issubset(info.keys())
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "weather" in obs
    assert "price" in obs
    assert "battery_1" in obs


def test_observation_consistent_with_step_info(env):
    env.reset()

    obs, _, _, _, info = env.step({})

    observed_generation = _val(obs["solar_1"]["power"]) + _val(obs["wind_1"]["power"])
    observed_load = _val(obs["load_1"]["power"])

    assert abs(observed_generation - info["generation"]) < 1e-3
    assert abs(observed_load - info["load_demand"]) < 1e-3


def test_battery_observation_contains_control_limits(env):
    env.reset()
    obs, _, _, _, _ = env.step({})

    battery = obs["battery_1"]
    assert "soc" in battery
    assert "max_charge_kw" in battery
    assert "max_discharge_kw" in battery
    assert "full_soc_threshold" in battery
    assert "min_discharge_soc" in battery
    assert 0.0 <= _val(battery["soc"]) <= 1.0


def test_observation_matches_space(env):
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)

    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        if terminated:
            env.reset()


def test_financial_delta_uses_price(env):
    env.reset()
    obs, _, _, _, info = env.step({})

    assert "import_cost" in info
    assert "export_revenue" in info
    assert "grid_financial_delta" in info
    assert isinstance(info["import_cost"], float)
    assert isinstance(info["export_revenue"], float)


def test_time_features_are_cyclical(env):
    obs, _ = env.reset()
    assert "time_of_day_sin" in obs
    assert "time_of_day_cos" in obs
    assert -1.0 <= _val(obs["time_of_day_sin"]) <= 1.0
    assert -1.0 <= _val(obs["time_of_day_cos"]) <= 1.0
