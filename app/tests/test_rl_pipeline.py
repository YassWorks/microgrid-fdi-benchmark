from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np

from app.src.attacks.base import BaseAttacker
from app.src.attacks.rl_attacker import RLAttacker
from app.src.attacks.train.adversarial_wrapper import AdversarialAttackWrapper
from app.src.config.component_registry import load_config
from app.src.rl.wrappers.action_smoothing_wrapper import (
    MicrogridActionSmoothingWrapper,
)
from app.src.utils import model_saver
from app.src.utils.component_factory import build_env


class RecordingEnvAttacker(BaseAttacker):
    observation_attack_scope = "env"

    def __init__(self):
        super().__init__(enabled_surfaces=["observation"])
        self.observation_key_sets: list[set[str]] = []

    def attack_action(self, ctx: dict, action: dict) -> dict:
        return action

    def attack_results(self, results: dict, components: dict, ctx: dict) -> dict:
        return results

    def attack_observation(self, obs: dict) -> dict:
        self.observation_key_sets.append(set(obs.keys()))
        return obs


def test_adversarial_wrapper_uses_full_observation_space():
    env = build_env(load_config(), attacker=None)
    wrapper = AdversarialAttackWrapper(
        env=env,
        victim_ems=None,
        k_history=5,
        max_delta=0.05,
    )

    attacker_obs, _ = wrapper.reset(seed=0)
    structure = wrapper._attacker_utils._obs_structure

    assert attacker_obs.shape == wrapper.observation_space.shape
    assert wrapper.observation_space.shape[0] == (
        structure["total_dims"] + 5 * structure["spoofable_count"]
    )


def test_env_scoped_attacker_receives_full_ems_observation():
    attacker = RecordingEnvAttacker()
    env = build_env(load_config(), attacker=attacker)

    env.reset(seed=0)
    env.step(env.action_space.sample())

    assert len(attacker.observation_key_sets) == 2
    for keys in attacker.observation_key_sets:
        assert "balance" in keys
        assert "action_history" in keys
        assert "solar_1" in keys
        assert "weather" in keys


def test_rl_attacker_reset_clears_history():
    attacker = RLAttacker(enabled_surfaces=["observation"], k_history=5, max_delta=0.05)
    attacker._delta_history = [np.ones(3, dtype=np.float32)]

    attacker.reset()

    assert attacker._delta_history == []


def test_rl_attacker_vecnormalize_uses_model_dimension(monkeypatch):
    artifact_dir = Path.cwd() / ".cache" / "test-artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    vec_path = artifact_dir / "attacker_vecnormalize.pkl"
    vec_path.write_bytes(b"dummy")

    attacker = RLAttacker(enabled_surfaces=["observation"], k_history=5, max_delta=0.05)
    attacker._obs_structure = {
        "total_dims": 42,
        "spoofable_count": 24,
    }
    attacker._model_obs_dim = 198

    captured = {}

    def fake_load(path, dummy_vec):
        captured["shape"] = dummy_vec.observation_space.shape

        class DummyVecNormalize:
            def normalize_obs(self, obs):
                return obs

        return DummyVecNormalize()

    monkeypatch.setattr("app.src.attacks.rl_attacker.VecNormalize.load", fake_load)

    attacker._vec_normalize_path = str(vec_path)
    attacker._ensure_vec_normalize_loaded()

    assert captured["shape"] == (198,)
    assert attacker._vec_normalize is not None


def test_shared_timestamp_is_used_for_saved_artifacts(monkeypatch):
    artifact_dir = Path.cwd() / ".cache" / "test-artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setitem(model_saver.settings.default_paths, "models", str(artifact_dir))

    class DummyArtifact:
        def __init__(self):
            self.saved_paths: list[Path] = []

        def save(self, path):
            self.saved_paths.append(Path(path))

    model = DummyArtifact()
    normalizer = DummyArtifact()

    timestamp = "20260601000000"
    model_path = model_saver.save_model(model, timestamp=timestamp)
    normalizer_path = model_saver.save_normalizer(normalizer, timestamp=timestamp)

    assert model_path.name == f"{timestamp}_sac_microgrid.zip"
    assert normalizer_path.name == f"{timestamp}_vecnormalize.pkl"
    assert model.saved_paths[0] == model_path
    assert normalizer.saved_paths[0] == normalizer_path


def test_action_smoothing_wrapper_reset_state():
    import gymnasium as gym

    class DummyEnv(gym.Env):
        metadata: ClassVar[dict] = {}

        def __init__(self):
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            self.observation_space = gym.spaces.Box(
                -1.0, 1.0, shape=(1,), dtype=np.float32
            )

        def reset(self, **kwargs):
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

    wrapper = MicrogridActionSmoothingWrapper(DummyEnv(), smoothing_alpha=0.5)
    wrapper.action(np.array([1.0, -1.0], dtype=np.float32))
    assert wrapper._last_action is not None

    wrapper.reset_state()

    assert wrapper._last_action is None
