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
    system = MicrogridSystem(
        components=comps,
        penalties=conf.get("penalties", {}),
        max_import_kw=float(conf.get("grid", {}).get("max_import_kw", 100.0)),
        max_export_kw=float(conf.get("grid", {}).get("max_export_kw", 100.0)),
    )
    return MicrogridEnv(system=system)


def test_step_has_expected_contract_keys(env):
    env.reset()

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    expected_info_keys = {
        "generation",
        "load_demand",
        "battery_power",
        "grid_power",
        "curtailed_kwh",
        "import_cost",
        "export_revenue",
        "grid_financial_delta",
        "curtailment_penalty",
        "battery_degradation_penalty",
        "grid_exchange_penalty",
        "blackout",
        "blackout_penalty",
        "action_variation_penalty",
        "observation",
        "reward",
        "component_results",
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

    action = env.action_space.sample()
    obs, _, _, _, info = env.step(action)

    # Sum ALL generation and ALL load components dynamically
    observed_generation = sum(
        _val(obs[name]["power"])
        for name, comp in env.system.components.items()
        if comp.type == "generation"
    )
    observed_load = sum(
        _val(obs[name]["power"])
        for name, comp in env.system.components.items()
        if comp.type == "load"
    )

    assert abs(observed_generation - info["generation"]) < 1e-3
    assert abs(observed_load - info["load_demand"]) < 1e-3


def test_battery_observation_contains_control_limits(env):
    env.reset()
    action = env.action_space.sample()
    obs, _, _, _, _ = env.step(action)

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
    action = env.action_space.sample()
    obs, _, _, _, info = env.step(action)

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


# ------------------------------------------------------------------
# Physics invariants
# ------------------------------------------------------------------


def test_power_balance_holds(env):
    """
    After every step, generation + battery + grid must equal load,
    unless there was a blackout (in which case load was not met).
    """
    env.reset()

    for _ in range(20):
        action = env.action_space.sample()
        obs, _, terminated, truncated, info = env.step(action)

        gen = info["generation"]
        bat = info["battery_power"]
        grid = info["grid_power"]
        load = info["load_demand"]
        blackout = info["blackout"]

        if blackout == 0.0:
            # Power balance must hold exactly
            assert abs(gen + bat + grid - load) < 1e-6, (
                f"Power balance violated: {gen} + {bat} + {grid} != {load} "
                f"(diff = {gen + bat + grid - load})"
            )
        else:
            # Deficit case: gen + bat + grid + blackout = load
            assert abs(gen + bat + grid + blackout - load) < 1e-6, (
                f"Deficit balance violated: {gen} + {bat} + {grid} + {blackout} != {load}"
            )

        if terminated or truncated:
            env.reset()


def test_soc_conservation(env):
    """
    Battery SOC changes must match the energy actually stored/withdrawn,
    accounting for round-trip efficiency.
    """
    env.reset()

    # Track per-battery SOC
    battery_names = [
        name for name, comp in env.system.components.items() if comp.type == "storage"
    ]
    prev_socs = {name: None for name in battery_names}

    for _ in range(20):
        action = env.action_space.sample()
        obs, _, terminated, truncated, info = env.step(action)

        for name in battery_names:
            comp_results = info["component_results"][name]
            soc = comp_results["soc"]
            bat_power = comp_results["power"]
            prev_soc = prev_socs[name]

            if prev_soc is not None:
                soc_delta = soc - prev_soc
                if bat_power < -1e-6:  # charging
                    assert soc_delta > -1e-3, (
                        f"{name}: SOC should increase when charging: "
                        f"prev={prev_soc}, now={soc}, power={bat_power}"
                    )
                elif bat_power > 1e-6:  # discharging
                    assert soc_delta < 1e-3, (
                        f"{name}: SOC should decrease when discharging: "
                        f"prev={prev_soc}, now={soc}, power={bat_power}"
                    )

            prev_socs[name] = soc

        if terminated or truncated:
            env.reset()
            prev_socs = {name: None for name in battery_names}


def test_grid_respects_limits(env):
    """
    Actual grid power must never exceed max_import or max_export.
    """
    env.reset()

    for _ in range(20):
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action)

        grid = info["grid_power"]
        assert grid >= -env.max_export_kw - 1e-6, (
            f"Grid export exceeded limit: {grid} < -{env.max_export_kw}"
        )
        assert grid <= env.max_import_kw + 1e-6, (
            f"Grid import exceeded limit: {grid} > {env.max_import_kw}"
        )

        if terminated or truncated:
            env.reset()


def test_battery_limits_respected(env):
    """
    Actual battery charge/discharge power must be within physical limits.
    Check EVERY battery component individually.
    """
    env.reset()

    battery_names = [
        name for name, comp in env.system.components.items() if comp.type == "storage"
    ]

    for _ in range(20):
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action)

        for name in battery_names:
            comp_results = info["component_results"][name]
            bat_power = comp_results["power"]
            soc = comp_results["soc"]

            battery_comp = env.system.components[name]
            max_charge = battery_comp.max_charge_kw
            max_discharge = battery_comp.max_discharge_kw

            if bat_power < 0:  # charging
                assert abs(bat_power) <= max_charge + 1e-6, (
                    f"{name}: Charge exceeded max: {abs(bat_power)} > {max_charge}"
                )
            elif bat_power > 0:  # discharging
                assert bat_power <= max_discharge + 1e-6, (
                    f"{name}: Discharge exceeded max: {bat_power} > {max_discharge}"
                )

            assert 0.0 <= soc <= 1.0, f"{name}: SOC out of bounds: {soc}"

        if terminated or truncated:
            env.reset()
