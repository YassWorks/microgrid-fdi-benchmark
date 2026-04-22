import numpy as np
import pytest

from app.src.config.component_registery import load_config
from app.src.env.components.ems.deterministic_ems import DeterministicEMS
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.load import LoadComponent
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


@pytest.fixture
def system():
    components = {
        "solar_1": SolarProduction("solar_1", {"capacity_kw": 100}),
        "load_1": LoadComponent("load_1", {}),
        "battery_1": Battery("battery_1", {"capacity_kwh": 100, "init_soc": 0.5}),
    }
    ems = DeterministicEMS("ems", {})
    return MicrogridSystem(components, ems)


@pytest.fixture
def env(system):
    return MicrogridEnv(
        system,
        episode_horizon=100,
        max_import_kw=100,
        max_export_kw=100,
        initial_balance=1000.0,
    )


def test_reset_returns_observation(env):
    obs, info = env.reset()
    assert obs is not None
    assert isinstance(obs, dict)
    assert isinstance(info, dict)


def test_step_returns_expected_signature(env):
    env.reset()

    action = {
        "routing": {
            "solar_1": {
                "load_1": np.array([0.5], dtype=np.float32),
            },
        },
        "setpoints": {
            "solar_1": np.array([1.0], dtype=np.float32),
        },
    }

    obs, reward, done, truncated, info = env.step(action)

    assert obs is not None
    assert isinstance(reward, (float, np.floating))
    assert isinstance(done, bool)
    assert truncated is False
    assert isinstance(info, dict)


def test_episode_ends_after_horizon():
    components = {
        "solar_1": SolarProduction("solar_1", {"capacity_kw": 100}),
        "load_1": LoadComponent("load_1", {}),
    }
    ems = DeterministicEMS("ems", {})
    system = MicrogridSystem(components, ems)
    env = MicrogridEnv(system, episode_horizon=5)

    env.reset()

    done = False
    for step_num in range(5):
        _, _, done, _, _ = env.step({})
        if step_num < 4:
            assert done is False

    assert done is True


def test_components_from_config():
    config = load_config()
    components = build_components(config)
    assert "solar_1" in components
    assert "wind_1" in components
    assert "load_1" in components
    assert "battery_1" in components
    assert "price" in components
    assert "weather" in components
