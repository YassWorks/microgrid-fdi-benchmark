from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.attacks.rl_attacker import (
    _NON_SPOOFABLE_CONTAINERS,
    _SPOOFABLE_LEAF_KEYS,
    RLAttacker,
)


class AdversarialAttackWrapper(gym.Env):
    """
    Wraps a MicrogridEnv + frozen victim EMS into a Gymnasium environment
    for training an RL-based attacker policy via SB3.

    The attacker operates on the same flattened observation scope used at
    inference time by ``RLAttacker``: the full observation vector plus a
    history of past attack deltas.

    Attacker policy observation:
        Box(N + k*M,)
        [flat_full_obs (N), zero pad, delta_t-k (M), ..., delta_t-1 (M)]

    Attacker policy action:
        Box(-max_delta, +max_delta, (M,))

    Step flow:
        1. Apply attacker's delta to the current true observation
        2. Feed attacked observation to the frozen victim EMS
        3. Step the inner env with the victim's action
        4. Return attacker_obs + (-victim_reward)
    """

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        env: gym.Env,
        victim_ems,
        k_history: int = 5,
        max_delta: float = 0.05,
    ):
        super().__init__()

        self._inner_env = env
        self._victim_ems = victim_ems
        self._k = k_history
        self._max_delta = max_delta

        self._delta_history: list[np.ndarray] = []
        self._true_obs: dict | None = None

        self._N, self._M = self._compute_structure(env.observation_space)

        obs_dim = self._N + self._k * self._M
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -max_delta, max_delta, (self._M,), dtype=np.float32
        )

        self._attacker_utils: RLAttacker | None = None

    def reset(self, **kwargs):
        self._true_obs, info = self._inner_env.reset(**kwargs)
        self._delta_history.clear()
        if hasattr(self._victim_ems, "reset"):
            self._victim_ems.reset()

        if self._attacker_utils is None:
            self._attacker_utils = RLAttacker(
                enabled_surfaces=["observation"],
                k_history=self._k,
                max_delta=self._max_delta,
            )
            self._attacker_utils._obs_structure = (
                self._attacker_utils._build_obs_structure(self._true_obs)
            )
        else:
            self._attacker_utils.reset()

        return self._build_attacker_obs(), info

    def step(self, delta):
        delta = np.asarray(delta, dtype=np.float32).flatten()
        delta = np.clip(delta, -self._max_delta, self._max_delta)

        attacked = self._attacker_utils._apply_deltas(self._true_obs, delta)
        victim_action = self._victim_ems.decide(attacked)
        self._true_obs, reward, terminated, truncated, info = self._inner_env.step(
            victim_action
        )

        self._delta_history.append(delta)
        if len(self._delta_history) > self._k:
            self._delta_history.pop(0)

        return self._build_attacker_obs(), -reward, terminated, truncated, info

    def render(self):
        if hasattr(self._inner_env, "render"):
            return self._inner_env.render()
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_attacker_obs(self) -> np.ndarray:
        flat = self._attacker_utils._flatten_obs(self._true_obs)
        parts = [flat]
        history = self._delta_history[-self._k :]
        pad = self._k - len(history)
        for _ in range(pad):
            parts.append(np.zeros(self._M, dtype=np.float32))
        parts.extend(history)
        return np.concatenate(parts)

    @staticmethod
    def _compute_structure(obs_space):
        """Walk the Dict observation-space tree to count total and spoofable dims."""
        total = 0
        spoofable = 0

        def walk(space, path=()):
            nonlocal total, spoofable
            if isinstance(space, spaces.Dict):
                for k in sorted(space.spaces.keys()):
                    walk(space.spaces[k], path + (k,))
            elif isinstance(space, spaces.Box):
                dim = int(np.prod(space.shape))
                total += dim
                leaf_key = path[-1] if path else ""
                if leaf_key in _SPOOFABLE_LEAF_KEYS and not {
                    p for p in path if p in _NON_SPOOFABLE_CONTAINERS
                }:
                    spoofable += dim

        walk(obs_space)
        return total, spoofable
