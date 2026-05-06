from gymnasium import spaces
import numpy as np
import gymnasium as gym


class MicrogridObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        self.keys = []
        self.obs_dim = self._compute_dim(env.observation_space)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

    def _compute_dim(self, space):
        if isinstance(space, spaces.Box):
            return int(np.prod(space.shape))

        elif isinstance(space, spaces.Dict):
            dim = 0
            for key, subspace in space.spaces.items():
                self.keys.append(key)
                dim += self._compute_dim(subspace)
            return dim

    def observation(self, obs):
        flat = []

        def flatten(o):
            if isinstance(o, dict):
                for v in o.values():
                    flatten(v)
            else:
                flat.extend(o.flatten())

        flatten(obs)

        return np.array(flat, dtype=np.float32)
