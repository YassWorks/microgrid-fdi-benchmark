from __future__ import annotations

import gymnasium as gym
import numpy as np


class MicrogridActionSmoothingWrapper(gym.ActionWrapper):
    """Apply exponential smoothing to the flat SAC action before MicrogridActionWrapper maps it to setpoints."""

    def __init__(self, env, smoothing_alpha: float = 0.7):
        super().__init__(env)

        if not 0.0 < smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in the interval (0, 1].")

        self.smoothing_alpha = float(smoothing_alpha)
        self._last_action: np.ndarray | None = None

    def reset(self, **kwargs):
        self.reset_state()
        return self.env.reset(**kwargs)

    def reset_state(self) -> None:
        self._last_action = None

    def action(self, action):
        current = np.asarray(action, dtype=np.float32).flatten()

        if self._last_action is None or self._last_action.shape != current.shape:
            smoothed = current
        else:
            smoothed = (
                1.0 - self.smoothing_alpha
            ) * self._last_action + self.smoothing_alpha * current

        self._last_action = smoothed.copy()

        low = np.asarray(self.action_space.low, dtype=np.float32).flatten()
        high = np.asarray(self.action_space.high, dtype=np.float32).flatten()

        return np.clip(smoothed, low, high)
