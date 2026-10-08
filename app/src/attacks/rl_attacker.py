from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.attacks.base import BaseAttacker

_SPOOFABLE_LEAF_KEYS = frozenset(
    {
        "power",
        "soc",
        "available_power",
        "price",
        "temperature",
        "cloud_cover",
        "wind_speed",
    }
)
_NON_SPOOFABLE_CONTAINERS = frozenset({"action_history"})


class RLAttacker(BaseAttacker):
    observation_attack_scope = "env"

    def __init__(
        self,
        enabled_surfaces: list[str] | None = None,
        model_path: str | None = None,
        vec_normalize_path: str | None = None,
        k_history: int = 5,
        max_delta: float = 0.05,
    ):
        super().__init__(enabled_surfaces)
        self._k = k_history
        self._max_delta = max_delta
        self._delta_history: list[np.ndarray] = []
        self._policy: SAC | None = None
        self._vec_normalize: VecNormalize | None = None
        self._obs_structure: dict[str, Any] | None = None
        self._vec_normalize_path: str | None = None
        self._model_obs_dim: int | None = None
        self._model_action_dim: int | None = None

        if model_path:
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"Attacker SAC model not found: {path}")
            self._policy = SAC.load(str(path))

        if vec_normalize_path:
            if not Path(vec_normalize_path).exists():
                raise FileNotFoundError(
                    f"Attacker VecNormalize not found: {vec_normalize_path}"
                )
            self._vec_normalize_path = vec_normalize_path

    def reset(self, ctx: dict | None = None) -> None:
        self._delta_history.clear()

    def attack_action(self, ctx: dict, action: dict) -> dict:
        return action  # design decision: adversarial RL will only attack observations

    def attack_results(self, results: dict, components: dict, ctx: dict) -> dict:
        return results  # design decision: adversarial RL will only attack observations

    def attack_observation(self, obs: dict) -> dict:
        if "observation" not in self._enabled or self._policy is None:
            return obs

        if self._obs_structure is None:
            self._obs_structure = self._build_obs_structure(obs)
            self._validate_model_compatibility()
            self._ensure_vec_normalize_loaded()

        flat_obs = self._flatten_obs(obs)
        attacker_obs = self._build_attacker_obs(flat_obs)
        delta = self._predict_delta(attacker_obs)
        attacked = self._apply_deltas(obs, delta)

        self._delta_history.append(delta)
        if len(self._delta_history) > self._k:
            self._delta_history.pop(0)

        return attacked

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_obs_structure(self, obs: dict) -> dict[str, Any]:
        spoofable_indices: list[int] = []
        spoofable_slices: list[tuple[int, int, tuple[str, ...]]] = []
        index_counter = 0

        def walk(d, path=()):
            nonlocal index_counter
            if isinstance(d, dict):
                for k in sorted(d.keys()):
                    walk(d[k], path + (k,))
            else:
                arr = np.asarray(d, dtype=np.float32)
                flat_size = int(np.prod(arr.shape))
                leaf_key = path[-1] if path else ""
                container_keys = {p for p in path if p in _NON_SPOOFABLE_CONTAINERS}
                if leaf_key in _SPOOFABLE_LEAF_KEYS and not container_keys:
                    spoofable_indices.extend(
                        range(index_counter, index_counter + flat_size)
                    )
                    spoofable_slices.append((index_counter, flat_size, path))
                index_counter += flat_size

        walk(obs)

        return {
            "spoofable_indices": np.array(spoofable_indices, dtype=int),
            "spoofable_slices": spoofable_slices,
            "total_dims": index_counter,
            "spoofable_count": len(spoofable_indices),
        }

    def _validate_model_compatibility(self):
        if self._policy is None:
            return
        M = self._obs_structure["spoofable_count"]
        expected_obs_dim = self._expected_obs_dim()

        policy_obs_shape = self._policy.observation_space.shape
        policy_action_shape = self._policy.action_space.shape
        self._model_obs_dim = (
            policy_obs_shape[0] if policy_obs_shape is not None else None
        )
        self._model_action_dim = (
            policy_action_shape[0] if policy_action_shape is not None else None
        )

        if policy_obs_shape is not None and policy_obs_shape[0] != expected_obs_dim:
            raise ValueError(
                "RLAttacker policy observation dimension mismatch: "
                f"policy expects {policy_obs_shape[0]}, current environment builds "
                f"{expected_obs_dim} (N={self._obs_structure['total_dims']}, "
                f"k={self._k}, M={M}). Use an attacker model trained with the same "
                "components, observation history, and observation scope."
            )

        if policy_action_shape is not None and policy_action_shape[0] != M:
            raise ValueError(
                "RLAttacker policy action dimension mismatch: "
                f"policy emits {policy_action_shape[0]}, current observation has "
                f"{M} spoofable dimensions."
            )

    def _expected_obs_dim(self) -> int:
        return (
            self._obs_structure["total_dims"]
            + self._k * self._obs_structure["spoofable_count"]
        )

    def _flatten_obs(self, obs: dict) -> np.ndarray:
        flat: list[float] = []

        def walk(d):
            if isinstance(d, dict):
                for k in sorted(d.keys()):
                    walk(d[k])
            else:
                flat.extend(np.asarray(d, dtype=np.float32).flatten().tolist())

        walk(obs)
        return np.array(flat, dtype=np.float32)

    def _build_attacker_obs(self, flat_obs: np.ndarray) -> np.ndarray:
        parts = [flat_obs]
        history = self._delta_history[-self._k :]
        pad_count = self._k - len(history)
        M = self._obs_structure["spoofable_count"]
        for _ in range(pad_count):
            parts.append(np.zeros(M, dtype=np.float32))
        parts.extend(history)
        return np.concatenate(parts)

    def _ensure_vec_normalize_loaded(self) -> None:
        if self._vec_normalize is not None or self._vec_normalize_path is None:
            return
        from pathlib import Path

        path = Path(self._vec_normalize_path)
        if not path.exists():
            raise FileNotFoundError(f"VecNormalize not found: {path}")
        obs_dim = self._model_obs_dim or self._expected_obs_dim()

        class _DummyObsEnv(gym.Env):
            observation_space = spaces.Box(
                -np.inf, np.inf, (obs_dim,), dtype=np.float32
            )
            action_space = spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)

            def reset(self, **kwargs):
                return np.zeros(obs_dim, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(obs_dim, dtype=np.float32), 0.0, False, False, {}

        dummy_vec = DummyVecEnv([lambda: _DummyObsEnv()])
        self._vec_normalize = VecNormalize.load(str(path), dummy_vec)

    def _predict_delta(self, attacker_obs: np.ndarray) -> np.ndarray:
        obs_2d = attacker_obs.reshape(1, -1)
        if self._vec_normalize is not None:
            obs_2d = self._vec_normalize.normalize_obs(obs_2d)
        delta, _ = self._policy.predict(obs_2d, deterministic=False)
        return np.clip(delta.flatten(), -self._max_delta, self._max_delta)

    def _apply_deltas(self, obs: dict, delta: np.ndarray) -> dict:
        result: dict[str, Any] = {}
        delta_idx = 0

        for k in sorted(obs.keys()):
            v = obs[k]
            if isinstance(v, dict):
                inner, delta_idx = self._apply_deltas_inner(v, delta, delta_idx, {k})
                result[k] = inner
            else:
                leaf_name = k
                container_keys = {k}
                if leaf_name in _SPOOFABLE_LEAF_KEYS and not (
                    container_keys & _NON_SPOOFABLE_CONTAINERS
                ):
                    arr = np.asarray(v, dtype=np.float32)
                    n = arr.size
                    perturbed = arr + delta[delta_idx : delta_idx + n].reshape(
                        arr.shape
                    )
                    result[k] = perturbed.astype(np.float32)
                    delta_idx += n
                else:
                    result[k] = v

        return result

    def _apply_deltas_inner(
        self, d: dict, delta: np.ndarray, delta_idx: int, parent_keys: set
    ) -> tuple[dict, int]:
        result: dict[str, Any] = {}
        for k in sorted(d.keys()):
            v = d[k]
            if isinstance(v, dict):
                inner, delta_idx = self._apply_deltas_inner(
                    v, delta, delta_idx, parent_keys | {k}
                )
                result[k] = inner
            else:
                all_keys = parent_keys | {k}
                if k in _SPOOFABLE_LEAF_KEYS and not (
                    all_keys & _NON_SPOOFABLE_CONTAINERS
                ):
                    arr = np.asarray(v, dtype=np.float32)
                    n = arr.size
                    perturbed = arr + delta[delta_idx : delta_idx + n].reshape(
                        arr.shape
                    )
                    result[k] = perturbed.astype(np.float32)
                    delta_idx += n
                else:
                    result[k] = v
        return result, delta_idx
