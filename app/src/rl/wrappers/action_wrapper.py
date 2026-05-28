import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MicrogridActionWrapper(gym.ActionWrapper):
    """
    Converts SAC continuous Box actions into the structured
    microgrid action dictionary expected by the environment.

    Each controllable device contributes exactly one scalar setpoint:
        * Generation : ``intensity``  → sigmoid → [0, 1]
        * Storage    : ``p_set``       → tanh  → [-1, 1] → scale to [low, high]
        * Grid       : ``p_set``       → tanh  → [-1, 1] → scale to [low, high]

    The wrapper reads the bounds directly from ``env.action_space`` so it
    stays in sync with any component configuration changes.
    """

    def __init__(self, env):
        super().__init__(env)

        # Ordered list of (component_name, setpoint_name, Box_space)
        self.action_items: list[tuple[str, str, spaces.Box]] = []
        for comp_name, comp_space in sorted(env.action_space.spaces.items()):
            if not isinstance(comp_space, spaces.Dict):
                continue
            for key, box in sorted(comp_space.spaces.items()):
                if isinstance(box, spaces.Box):
                    self.action_items.append((comp_name, key, box))

        self.total_dim = len(self.action_items)

        # SAC outputs unconstrained continuous actions
        self.action_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(self.total_dim,),
            dtype=np.float32,
        )

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def action(self, action):
        """Convert flat SAC action vector into structured action dict."""
        action = np.asarray(action, dtype=np.float32).flatten()

        action_dict: dict[str, dict[str, np.ndarray]] = {}

        for i, (comp_name, key, box) in enumerate(self.action_items):
            raw = action[i]

            if box.low >= 0:
                # Non-negative setpoint (e.g. intensity) -> sigmoid
                value = box.low + self._sigmoid(raw) * (box.high - box.low)
            else:
                # Signed setpoint (e.g. p_set) -> tanh then linear scale
                norm = np.tanh(raw)  # [-1, 1]
                value = box.low + (norm + 1.0) / 2.0 * (box.high - box.low)

            if comp_name not in action_dict:
                action_dict[comp_name] = {}
            action_dict[comp_name][key] = np.asarray(value, dtype=np.float32).reshape(1)

        return action_dict
