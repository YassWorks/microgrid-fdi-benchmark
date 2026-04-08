import numpy as np
import pytest

from app.src.env.smart_microgrid_env import SmartMicrogridEnv


def test_reset_returns_valid_observation_and_info():
    env = SmartMicrogridEnv()

    obs, info = env.reset()

    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert obs[0] == pytest.approx(0.0)
    assert isinstance(info, dict)


def test_step_returns_expected_gymnasium_signature():
    env = SmartMicrogridEnv()
    env.reset()

    action = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    obs, reward, done, truncated, info = env.step(action)

    assert obs.shape == (7,)
    assert obs[0] == pytest.approx(1.0)
    assert isinstance(reward, float | np.floating)
    assert isinstance(done, bool)
    assert truncated is False
    assert isinstance(info, dict)


def test_episode_ends_after_more_than_100_steps():
    env = SmartMicrogridEnv()
    env.reset()

    action = np.zeros(3, dtype=np.float32)
    done = False
    for _ in range(101):
        _, _, done, _, _ = env.step(action)

    assert done is True
