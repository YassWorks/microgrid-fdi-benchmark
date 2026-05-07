import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MicrogridObsWrapper(gym.ObservationWrapper):
    """
        Flattens nested Dict observations into a single vector
        compatible with Stable-Baselines3 SAC.

        Ensures:
        - deterministic ordering
        - scalable flattening
        - compatibility with dynamic components
    """

    def __init__(self, env):
        super().__init__(env)

        self.obs_dim = self._compute_dim(
            env.observation_space
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

    def _compute_dim(self, space):
        """
        Recursively compute flattened observation dimension.
        """

        if isinstance(space, spaces.Box):
            return int(np.prod(space.shape))

        if isinstance(space, spaces.Dict):
            dim = 0

            # IMPORTANT:
            # deterministic ordering
            for key in sorted(space.spaces.keys()):
                dim += self._compute_dim(
                    space.spaces[key]
                )

            return dim

        raise TypeError(
            f"Unsupported space type: {type(space)}"
        )

    def observation(self, obs):
        """
        Flatten nested observation dict into vector.
        """

        flat_obs = []

        def flatten(x):
            if isinstance(x, dict):

                # IMPORTANT: deterministic ordering config
                for key in sorted(x.keys()):
                    flatten(x[key])

            else:
                arr = np.asarray(x, dtype=np.float32)
                flat_obs.extend(arr.flatten())

        flatten(obs)

        return np.asarray(flat_obs, dtype=np.float32)