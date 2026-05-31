from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.attacks.rl_attacker import (
    RLAttacker,
    _SPOOFABLE_LEAF_KEYS,
    _NON_SPOOFABLE_CONTAINERS,
)


_GLOBAL_OBS_KEYS = frozenset({
    "time_of_day_sin", "time_of_day_cos", "episode_progress",
    "balance", "reward_history", "max_import_kw", "max_export_kw",
    "action_history",
})


class AdversarialAttackWrapper(gym.Env):
    """
    Wraps a MicrogridEnv + frozen victim EMS into a Gymnasium environment
    for training an RL-based attacker policy via SB3.

    The attacker operates on the same observation scope that
    ``MicrogridSystem._apply_observation_attack`` sees at inference time
    — raw component observations without global/time/history keys.

    Attacker policy observation:
        Box(N + k*M,)
        [flat_component_obs (N), delta_t-1 (M), ..., delta_t-k (M)]

    Attacker policy action:
        Box(-max_delta, +max_delta, (M,))

    Step flow:
        1. Apply attacker's delta to the current true observation
        2. Feed attacked observation to the frozen victim EMS
        3. Step the inner env with the victim's action
        4. Return attacker_obs + (-victim_reward)
    """

    metadata = {"render_modes": []}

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

        if self._attacker_utils is None:
            raw_obs = _strip_global(self._true_obs)
            self._attacker_utils = RLAttacker(
                enabled_surfaces=["observation"],
                k_history=self._k,
                max_delta=self._max_delta,
            )
            self._attacker_utils._obs_structure = (
                self._attacker_utils._build_obs_structure(raw_obs)
            )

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
        raw = _strip_global(self._true_obs)
        flat = self._attacker_utils._flatten_obs(raw)
        parts = [flat]
        for h in self._delta_history[-self._k :]:
            parts.append(h)
        pad = self._k - len(self._delta_history)
        for _ in range(pad):
            parts.append(np.zeros(self._M, dtype=np.float32))
        return np.concatenate(parts)

    @staticmethod
    def _compute_structure(obs_space):
        """Walk the Dict observation-space tree to count total and spoofable dims,
        excluding global-level keys that the attacker never sees at inference."""
        total = 0
        spoofable = 0

        def walk(space, path=()):
            nonlocal total, spoofable
            if isinstance(space, spaces.Dict):
                for k in sorted(space.spaces.keys()):
                    if not path and k in _GLOBAL_OBS_KEYS:
                        continue
                    walk(space.spaces[k], path + (k,))
            elif isinstance(space, spaces.Box):
                dim = int(np.prod(space.shape))
                total += dim
                leaf_key = path[-1] if path else ""
                if leaf_key in _SPOOFABLE_LEAF_KEYS:
                    if not {p for p in path if p in _NON_SPOOFABLE_CONTAINERS}:
                        spoofable += dim

        walk(obs_space)
        return total, spoofable


def _strip_global(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if k not in _GLOBAL_OBS_KEYS}
