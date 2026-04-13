import numpy as np
import pytest

from app.src.env.microgrid import MicrogridEnv
from gymnasium.utils.env_checker import check_env


def test_check_env():
    env = MicrogridEnv()
    check_env(env, skip_render_check=True)


def test_reset_returns_observation_matching_space():
    env = MicrogridEnv()

    obs, info = env.reset()

    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs[0] == pytest.approx(0.0)
    assert isinstance(info, dict)


def test_step_returns_expected_gymnasium_signature():
    env = MicrogridEnv()
    env.reset()

    action = np.zeros(4, dtype=np.float32)
    obs, reward, done, truncated, info = env.step(action)

    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    assert obs[0] == pytest.approx(1.0)
    assert isinstance(reward, float | np.floating)
    assert isinstance(done, bool)
    assert truncated is False
    assert isinstance(info, dict)
    assert info["used_sampled_action"] is True
    assert np.asarray(info["sampled_action"]).shape == env.action_space.shape


def test_episode_ends_after_horizon():
    env = MicrogridEnv(episode_horizon=5)
    env.reset()

    action = np.zeros(4, dtype=np.float32)
    done = False
    for _ in range(5):
        _, _, done, _, _ = env.step(action)

    assert done is True
