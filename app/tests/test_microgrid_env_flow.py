from app.src.config.component_registery import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


def _build_env() -> MicrogridEnv:
    conf = load_config()
    comps = build_components(conf)
    system = MicrogridSystem(components=comps, penalties={})
    return MicrogridEnv(system=system)


def test_step_has_expected_contract_keys():
    env = _build_env()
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
        "grid_balance_delta",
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


def test_observation_consistent_with_step_info():
    env = _build_env()
    env.reset()

    obs, _, _, _, info = env.step({})

    observed_generation = obs["solar_1"]["power"] + obs["wind_1"]["power"]
    observed_load = obs["load_1"]["power"]

    assert observed_generation == info["generation"]
    assert observed_load == info["load_demand"]


def test_battery_observation_contains_control_limits():
    env = _build_env()
    env.reset()
    obs, _, _, _, _ = env.step({})

    battery = obs["battery_1"]
    assert "soc" in battery
    assert "max_charge_kw" in battery
    assert "max_discharge_kw" in battery
    assert "full_soc_threshold" in battery
    assert "min_discharge_soc" in battery
    assert 0.0 <= battery["soc"] <= 1.0
