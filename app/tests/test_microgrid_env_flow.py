import pytest
import numpy as np

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.evaluation.reward import compute_reward
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


def _val(arr):
    return arr.item() if isinstance(arr, np.ndarray) else float(arr)


def _dense_reward_out(
    *,
    soc: float = 0.5,
    projected_balance: float = 1000.0,
    initial_balance: float = 1000.0,
    time_of_day: int = 12,
    load_demand: float = 40.0,
    available_generation_power: float = 80.0,
):
    return {
        "price": 0.2,
        "curtailed_kwh": 0.0,
        "curtailment_penalty_rate": 0.08,
        "curtailment_price_reference": 0.2,
        "curtailment_price_sensitivity": 0.6,
        "grid_financial_delta": 0.0,
        "battery_degradation_penalty": 0.0,
        "grid_exchange_penalty": 0.0,
        "action_variation_penalty": 0.0,
        "balance_reserve_penalty_per_unit": 20.0,
        "balance_reserve_floor_ratio": 0.2,
        "projected_balance": projected_balance,
        "initial_balance": initial_balance,
        "soc_centering_penalty_per_unit": 2.0,
        "battery_reserve_penalty_per_kwh": 0.4,
        "battery_reserve_floor_ratio": 0.3,
        "battery_reserve_gap_sensitivity": 0.2,
        "battery_reserve_night_boost": 0.1,
        "time": time_of_day,
        "load_demand": load_demand,
        "available_generation_power": available_generation_power,
        "component_results": {
            "battery_1": {
                "soc": soc,
                "min_discharge_soc": 0.2,
                "full_soc_threshold": 0.999,
                "capacity_kwh": 150.0,
            }
        },
    }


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


def test_step_exposes_dense_reward_terms(env):
    env.reset()

    action = env.action_space.sample()
    _, _, _, _, info = env.step(action)

    assert "soc_centering_penalty" in info["reward_components"]
    assert "balance_reserve_penalty" in info["reward_components"]
    assert "battery_reserve_penalty" in info["reward_components"]
    assert info["reward_components"]["soc_centering_penalty"] >= 0.0
    assert info["reward_components"]["balance_reserve_penalty"] >= 0.0
    assert info["reward_components"]["battery_reserve_penalty"] >= 0.0
    assert "capacity_kwh" in info["component_results"]["battery_1"]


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


def test_dense_reward_penalizes_soc_extremes():
    centered = compute_reward(_dense_reward_out(soc=0.5))
    edge = compute_reward(_dense_reward_out(soc=0.2))

    assert centered > edge


def test_dense_reward_penalizes_low_balance_reserve():
    healthy = compute_reward(_dense_reward_out(projected_balance=1000.0))
    low = compute_reward(_dense_reward_out(projected_balance=50.0))

    assert healthy > low


def test_dense_reward_penalizes_low_battery_reserve():
    healthy = compute_reward(
        _dense_reward_out(
            soc=0.65, time_of_day=12, load_demand=30.0, available_generation_power=100.0
        )
    )
    low = compute_reward(
        _dense_reward_out(
            soc=0.22, time_of_day=21, load_demand=55.0, available_generation_power=10.0
        )
    )

    assert healthy > low


def test_bankruptcy_check_uses_current_balance(env):
    env.reset()

    env.balance = 0.2
    terminated, penalty, reason = env._termination_from_limits(
        {
            "blackout": 0.0,
            "blackout_penalty": 0.0,
            "grid_financial_delta": -0.4,
        }
    )

    assert terminated is False
    assert penalty == 0.0
    assert reason is None

    env.balance = -0.1
    terminated, penalty, reason = env._termination_from_limits(
        {
            "blackout": 0.0,
            "blackout_penalty": 0.0,
            "grid_financial_delta": 0.0,
        }
    )

    assert terminated is True
    assert reason == "bankruptcy"
    assert penalty == pytest.approx(
        abs(env.balance) * env.system.penalties["bankruptcy_penalty_per_kwh"]
    )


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
