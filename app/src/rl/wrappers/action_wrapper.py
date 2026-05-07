import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MicrogridActionWrapper(gym.ActionWrapper):
    """
        Converts SAC continuous Box actions into the structured
        microgrid action dictionary expected by the environment.

        Routing semantics:
        - Values are independent activation weights in [0,1]
        - NOT probability distributions
        - Supports sparse and multi-route activation

        Setpoints semantics:
        - Generator activation/intensity in [0,1]
    """

    def __init__(self, env):
        super().__init__(env)

        routing_space = env.action_space["routing"]

        self.sources = sorted(routing_space.spaces.keys())

        self.sinks = sorted(
            next(iter(routing_space.spaces.values())).spaces.keys()
        )

        self.generators = sorted(
            env.action_space["setpoints"].spaces.keys()
        )

        self.n_sources = len(self.sources)
        self.n_sinks = len(self.sinks)
        self.n_generators = len(self.generators)

        # Routing matrix size
        self.routing_dim = self.n_sources * self.n_sinks

        # Generator setpoints
        self.setpoint_dim = self.n_generators

        self.total_dim = self.routing_dim + self.setpoint_dim

        # SAC outputs unconstrained continuous actions
        self.action_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(self.total_dim,),
            dtype=np.float32,
        )

    @staticmethod
    def _sigmoid(x):
        """
            Numerically stable sigmoid.
            Maps (-inf, +inf) -> (0,1)
        """
        return 1.0 / (1.0 + np.exp(-x))

    def action(self, action):
        """
            Convert flat SAC action vector into structured action dict.
        """

        action = np.asarray(action, dtype=np.float32)

        # Split routing and setpoints
        routing_flat = action[: self.routing_dim]
        setpoints_flat = action[self.routing_dim:]

        # Reshape routing matrix
        routing_matrix = routing_flat.reshape(
            self.n_sources,
            self.n_sinks,
        )

        # Independent routing activation weights
        routing_matrix = self._sigmoid(routing_matrix)

        action_dict = {
            "routing": {},
            "setpoints": {},
        }

        # Build routing dictionary
        for i, src in enumerate(self.sources):
            action_dict["routing"][src] = {}

            for j, sink in enumerate(self.sinks):
                action_dict["routing"][src][sink] = np.array(
                    [routing_matrix[i, j]],
                    dtype=np.float32,
                )

        # Build setpoints dictionary
        for i, gen in enumerate(self.generators):
            setpoint = self._sigmoid(setpoints_flat[i])

            action_dict["setpoints"][gen] = np.array(
                [setpoint],
                dtype=np.float32,
            )

        return action_dict