import numpy as np
import pytest

from app.src.env.microgrid import MicrogridEnv
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.critical_load import CriticalLoadComponent
from gymnasium.utils.env_checker import check_env


@pytest.fixture
def default_system():
    """Create a default microgrid system for testing."""
    components = {
        "solar_1": SolarProduction("solar_1", {"capacity_kw": 100}),
        "battery_1": Battery(
            "battery_1",
            {
                "capacity_kwh": 100,
                "init_soc": 0.5,
                "max_discharge_kw": 20,
            },
        ),
        "load": CriticalLoadComponent("load", {}),
    }
    return MicrogridSystem(components)


def test_check_env(default_system):
    env = MicrogridEnv(default_system, episode_horizon=100)
    check_env(env, skip_render_check=True)


def test_env_creation_with_system(default_system):
    """Test that MicrogridEnv can be created with a MicrogridSystem."""
    env = MicrogridEnv(default_system, episode_horizon=100)
    assert env is not None
    assert env.system == default_system


def test_reset_returns_observation_matching_space(default_system):
    """Test reset returns proper observation."""
    env = MicrogridEnv(default_system)
    obs, info = env.reset()

    assert obs is not None
    assert isinstance(obs, dict)
    assert "supply_demand_gap" in obs
    assert "total_generation" in obs
    assert "total_load" in obs
    assert isinstance(info, dict)


def test_step_returns_expected_gymnasium_signature(default_system):
    """Test step returns proper gymnasium signature."""
    env = MicrogridEnv(default_system)
    env.reset()

    # Create action for all components
    action = {
        "solar_1": np.array([0.0], dtype=np.float32),
        "battery_1": np.array([0.5], dtype=np.float32),
        "load": np.array([0.0], dtype=np.float32),
    }

    obs, reward, done, truncated, info = env.step(action)

    assert obs is not None
    assert isinstance(reward, (float, np.floating))
    assert isinstance(done, bool)
    assert truncated is False
    assert isinstance(info, dict)


def test_episode_ends_after_horizon(default_system):
    """Test that episode ends after reaching horizon."""
    env = MicrogridEnv(default_system, episode_horizon=5)
    env.reset()

    action = {
        "solar_1": np.array([0.0], dtype=np.float32),
        "battery_1": np.array([0.0], dtype=np.float32),
        "load": np.array([0.0], dtype=np.float32),
    }

    done = False
    for step_num in range(5):
        _, _, done, _, _ = env.step(action)
        if step_num < 4:
            assert done is False

    assert done is True


def test_multiple_steps(default_system):
    """Test multiple consecutive steps."""
    env = MicrogridEnv(default_system, episode_horizon=10)
    env.reset()

    total_reward = 0
    for _ in range(10):
        action = {
            "solar_1": np.array([0.0], dtype=np.float32),
            "battery_1": np.array([0.2], dtype=np.float32),
            "load": np.array([0.0], dtype=np.float32),
        }
        _, reward, done, _, _ = env.step(action)
        total_reward += reward

        if done:
            break

    assert total_reward < 0  # Rewards are negative (penalty for gap)
