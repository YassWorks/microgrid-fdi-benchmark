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

        self.obs_dim = self._compute_dim(env.observation_space)

        # Build finite low/high bounds by concatenating underlying boxes.
        low_list = []
        high_list = []

        def collect_bounds(space):
            if isinstance(space, spaces.Box):
                low_list.extend(
                    np.asarray(space.low, dtype=np.float32).flatten().tolist()
                )
                high_list.extend(
                    np.asarray(space.high, dtype=np.float32).flatten().tolist()
                )
                return
            if isinstance(space, spaces.Dict):
                for key in sorted(space.spaces.keys()):
                    collect_bounds(space.spaces[key])
                return
            raise TypeError(f"Unsupported space type: {type(space)}")

        collect_bounds(env.observation_space)

        low_arr = np.asarray(low_list, dtype=np.float32)
        high_arr = np.asarray(high_list, dtype=np.float32)

        # Fallback to wide bounds if something went wrong
        if low_arr.size == 0:
            low_arr = -np.inf * np.ones((self.obs_dim,), dtype=np.float32)
            high_arr = np.inf * np.ones((self.obs_dim,), dtype=np.float32)

        self.observation_space = spaces.Box(
            low=low_arr, high=high_arr, dtype=np.float32
        )

    def _compute_dim(self, space):
        """
        Recursively compute flattened observation dimension.
        """

        if isinstance(space, spaces.Box):
            return int(np.prod(space.shape))

        if isinstance(space, spaces.Dict):
            dim = 0
            for key in sorted(space.spaces.keys()):
                dim += self._compute_dim(space.spaces[key])

            return dim

        raise TypeError(f"Unsupported space type: {type(space)}")

    def observation(self, obs):
        """
        Flatten nested observation dict into vector.
        """

        flat_obs = []

        def flatten(x):
            if isinstance(x, dict):
                for key in sorted(x.keys()):
                    flatten(x[key])

            else:
                arr = np.asarray(x, dtype=np.float32)
                flat_obs.extend(arr.flatten())

        flatten(obs)

        return np.asarray(flat_obs, dtype=np.float32)
