import numpy as np
import pytest

from app.src.env.components.ems.deterministic_ems import DeterministicEMS
from app.src.solver.myopic_lp import MyopicLPSolver

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_component_types() -> dict[str, str]:
    return {
        "solar_1": "generation",
        "battery_1": "storage",
        "load_1": "load",
        "price": "external",
    }


@pytest.fixture
def simple_observation() -> dict:
    """A balanced midday scenario: solar = 50 kW, load = 30 kW."""
    return {
        "time_of_day_sin": np.array([0.0], dtype=np.float32),
        "time_of_day_cos": np.array([1.0], dtype=np.float32),
        "balance": np.array([1000.0], dtype=np.float32),
        "max_import_kw": np.array([100.0], dtype=np.float32),
        "max_export_kw": np.array([100.0], dtype=np.float32),
        "solar_1": {
            "power": np.array([50.0], dtype=np.float32),
            "available_power": np.array([50.0], dtype=np.float32),
        },
        "battery_1": {
            "power": np.array([0.0], dtype=np.float32),
            "soc": np.array([0.5], dtype=np.float32),
            "max_charge_kw": np.array([20.0], dtype=np.float32),
            "max_discharge_kw": np.array([20.0], dtype=np.float32),
            "capacity_kwh": np.array([100.0], dtype=np.float32),
            "efficiency": np.array([0.95], dtype=np.float32),
            "full_soc_threshold": np.array([0.999], dtype=np.float32),
            "min_discharge_soc": np.array([0.2], dtype=np.float32),
        },
        "load_1": {
            "power": np.array([30.0], dtype=np.float32),
        },
        "price": {
            "price": np.array([0.2], dtype=np.float32),
        },
    }


@pytest.fixture
def deficit_observation(simple_observation) -> dict:
    """Same as simple but load exceeds all possible supply."""
    obs = dict(simple_observation)
    obs["load_1"] = {"power": np.array([500.0], dtype=np.float32)}
    return obs


@pytest.fixture
def bankruptcy_observation(simple_observation) -> dict:
    """
    Load is physically feasible (supply >= demand) but balance is too low
    to afford the necessary grid imports.
    """
    obs = dict(simple_observation)
    obs["balance"] = np.array([1.0], dtype=np.float32)
    # load = 100: need 50 import after solar (50) + battery (20) = 70
    # cost = 50 * 0.2 = 10, but balance = 1 -> bankruptcy
    obs["load_1"] = {"power": np.array([100.0], dtype=np.float32)}
    return obs


# ---------------------------------------------------------------------------
# MyopicLPSolver tests
# ---------------------------------------------------------------------------


class TestMyopicLPSolver:
    def test_solve_returns_action_dict(
        self, simple_component_types, simple_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(simple_observation, simple_component_types)

        assert "action" in result
        assert "fallback" in result
        assert result["fallback"] is False
        assert result["reason"] is None

        action = result["action"]
        assert "solar_1" in action
        assert "battery_1" in action
        assert "grid" in action

    def test_action_satisfies_power_balance(
        self, simple_component_types, simple_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(simple_observation, simple_component_types)
        action = result["action"]

        gen = float(action["solar_1"]["intensity"][0]) * float(
            simple_observation["solar_1"]["available_power"][0]
        )
        batt = float(action["battery_1"]["p_set"][0])
        grid = float(action["grid"]["p_set"][0])
        load = float(simple_observation["load_1"]["power"][0])

        # The LP enforces exact balance, so this should hold to within solver tolerance
        assert gen + batt + grid == pytest.approx(load, abs=1e-3)

    def test_action_respects_battery_bounds(
        self, simple_component_types, simple_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(simple_observation, simple_component_types)
        action = result["action"]

        p_batt = float(action["battery_1"]["p_set"][0])
        max_charge = float(simple_observation["battery_1"]["max_charge_kw"][0])
        max_discharge = float(simple_observation["battery_1"]["max_discharge_kw"][0])

        assert -max_charge <= p_batt <= max_discharge

    def test_fallback_on_supply_deficit(
        self, simple_component_types, deficit_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(deficit_observation, simple_component_types)

        assert result["fallback"] is True
        assert "supply deficit" in result["reason"].lower()
        action = result["action"]
        assert float(action["solar_1"]["intensity"][0]) == pytest.approx(1.0)
        assert float(action["battery_1"]["p_set"][0]) >= 0.0  # max discharge

    def test_fallback_on_bankruptcy_risk(
        self, simple_component_types, bankruptcy_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(bankruptcy_observation, simple_component_types)

        assert result["fallback"] is True
        assert "bankruptcy" in result["reason"].lower()

    def test_no_fallback_on_clean_scenario(
        self, simple_component_types, simple_observation
    ):
        solver = MyopicLPSolver()
        result = solver.solve(simple_observation, simple_component_types)
        assert result["fallback"] is False

    def test_solver_handles_no_storage(self):
        component_types = {
            "solar_1": "generation",
            "load_1": "load",
            "price": "external",
        }
        observation = {
            "time_of_day_sin": np.array([0.0], dtype=np.float32),
            "time_of_day_cos": np.array([1.0], dtype=np.float32),
            "balance": np.array([1000.0], dtype=np.float32),
            "max_import_kw": np.array([100.0], dtype=np.float32),
            "max_export_kw": np.array([100.0], dtype=np.float32),
            "solar_1": {
                "power": np.array([50.0], dtype=np.float32),
                "available_power": np.array([50.0], dtype=np.float32),
            },
            "load_1": {"power": np.array([30.0], dtype=np.float32)},
            "price": {"price": np.array([0.2], dtype=np.float32)},
        }
        solver = MyopicLPSolver()
        result = solver.solve(observation, component_types)
        assert result["fallback"] is False
        action = result["action"]
        assert "solar_1" in action
        assert "grid" in action

    def test_solver_handles_no_generation(self):
        component_types = {
            "battery_1": "storage",
            "load_1": "load",
            "price": "external",
        }
        observation = {
            "time_of_day_sin": np.array([0.0], dtype=np.float32),
            "time_of_day_cos": np.array([1.0], dtype=np.float32),
            "balance": np.array([1000.0], dtype=np.float32),
            "max_import_kw": np.array([100.0], dtype=np.float32),
            "max_export_kw": np.array([100.0], dtype=np.float32),
            "battery_1": {
                "power": np.array([0.0], dtype=np.float32),
                "soc": np.array([0.5], dtype=np.float32),
                "max_charge_kw": np.array([20.0], dtype=np.float32),
                "max_discharge_kw": np.array([20.0], dtype=np.float32),
                "capacity_kwh": np.array([100.0], dtype=np.float32),
                "efficiency": np.array([0.95], dtype=np.float32),
                "full_soc_threshold": np.array([0.999], dtype=np.float32),
                "min_discharge_soc": np.array([0.2], dtype=np.float32),
            },
            "load_1": {"power": np.array([10.0], dtype=np.float32)},
            "price": {"price": np.array([0.2], dtype=np.float32)},
        }
        solver = MyopicLPSolver()
        result = solver.solve(observation, component_types)
        assert result["fallback"] is False
        action = result["action"]
        assert "battery_1" in action
        assert "grid" in action


# ---------------------------------------------------------------------------
# DeterministicEMS wrapper tests
# ---------------------------------------------------------------------------


class TestDeterministicEMS:
    def test_decide_returns_action_dict(
        self, simple_component_types, simple_observation
    ):
        ems = DeterministicEMS(
            component_types=simple_component_types,
            solver_type="myopic_lp",
            penalties={},
        )
        action = ems.decide(simple_observation)

        assert "solar_1" in action
        assert "battery_1" in action
        assert "grid" in action
        assert "_ems_fallback_reason" not in action

    def test_decide_includes_fallback_flag_on_infeasibility(
        self, simple_component_types, deficit_observation
    ):
        ems = DeterministicEMS(
            component_types=simple_component_types,
            solver_type="myopic_lp",
            penalties={},
        )
        action = ems.decide(deficit_observation)
        assert "_ems_fallback_reason" in action
        assert "supply deficit" in action["_ems_fallback_reason"].lower()

    def test_decide_action_format_matches_env_expectations(
        self, simple_component_types, simple_observation
    ):
        ems = DeterministicEMS(
            component_types=simple_component_types,
            solver_type="myopic_lp",
            penalties={},
        )
        action = ems.decide(simple_observation)

        # Generation actions contain intensity as np.ndarray
        assert isinstance(action["solar_1"]["intensity"], np.ndarray)
        assert action["solar_1"]["intensity"].shape == (1,)
        assert 0.0 <= float(action["solar_1"]["intensity"][0]) <= 1.0

        # Storage actions contain p_set as np.ndarray
        assert isinstance(action["battery_1"]["p_set"], np.ndarray)
        assert action["battery_1"]["p_set"].shape == (1,)

        # Grid actions contain p_set as np.ndarray
        assert isinstance(action["grid"]["p_set"], np.ndarray)
        assert action["grid"]["p_set"].shape == (1,)


# ---------------------------------------------------------------------------
# Integration with the real environment
# ---------------------------------------------------------------------------


def test_ems_does_not_see_normalized_balance_as_bankruptcy():
    """The env exposes balance / initial_balance; the solver must rescale it."""
    from app.src.config.component_registry import load_config
    from app.src.utils.component_factory import build_ems, build_env

    conf = load_config()
    conf["ems"] = {"type": "deterministic"}
    env = build_env(conf, attacker=None)
    ems = build_ems(conf)

    obs, _ = env.reset(seed=0)
    for _ in range(48):
        action = ems.decide(obs)
        assert "_ems_fallback_reason" not in action
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
