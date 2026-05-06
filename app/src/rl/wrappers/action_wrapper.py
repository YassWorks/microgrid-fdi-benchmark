import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MicrogridActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

        self.sources = list(env.action_space["routing"].spaces.keys())
        self.sinks = list(
            next(iter(env.action_space["routing"].spaces.values())).spaces.keys()
        )
        self.generators = list(env.action_space["setpoints"].spaces.keys())

        self.n_sources = len(self.sources)
        self.n_sinks = len(self.sinks)
        self.n_generators = len(self.generators)

        # total action size
        self.routing_dim = self.n_sources * self.n_sinks
        self.setpoint_dim = self.n_generators

        total_dim = self.routing_dim + self.setpoint_dim

        self.action_space = spaces.Box(
            low=-5, high=5, shape=(total_dim,), dtype=np.float32
        )

    def action(self, action):

        routing_flat = action[: self.routing_dim]
        setpoints_flat = action[self.routing_dim :]

        routing = routing_flat.reshape(self.n_sources, self.n_sinks)

        # softmax per source
        routing = np.exp(routing) / np.sum(np.exp(routing), axis=1, keepdims=True)

        action_dict = {"routing": {}, "setpoints": {}}

        for i, src in enumerate(self.sources):
            action_dict["routing"][src] = {}
            for j, sink in enumerate(self.sinks):
                action_dict["routing"][src][sink] = np.array(
                    [routing[i, j]], dtype=np.float32
                )

        for i, gen in enumerate(self.generators):
            action_dict["setpoints"][gen] = np.array(
                [np.clip(setpoints_flat[i], 0, 1)], dtype=np.float32
            )

        return action_dict
