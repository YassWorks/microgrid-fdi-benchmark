import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.evaluation.simple_reward import get_simple_reward
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class MicrogridEnv(gym.Env):
    """Custom Gym environment for microgrid simulation."""

    def __init__(self, system: MicrogridSystem, episode_horizon=100):
        super().__init__()

        self.system = system
        self.episode_horizon = episode_horizon
        self.time = 0
        self.np_random = np.random.default_rng()
        self.balance = 1000.0  # initial balance for trading with the main grid

        self.action_space = spaces.Dict(
            {
                name: spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
                for name in system.components.keys()
            }
        )
        self.observation_space = spaces.Dict(
            {
                "supply_demand_gap": spaces.Box(
                    -1e4, 1e4, shape=(1,), dtype=np.float32
                ),
                "total_generation": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
                "total_load": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
                "balance": spaces.Box(0, 1e6, shape=(1,), dtype=np.float32),
            }
        )
        logger.info(
            f"Initialized MicrogridEnv with:\n\n"
            f"Action Space:\n{self.action_space}\n\n"
            f"Observation Space:\n{self.observation_space}\n"
        )

    def _ctx(self, action):
        return {
            "time": self.time,
            "rng": self.np_random,
            "action": action,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        ctx = self._ctx({})

        self.system.reset(ctx)
        out = self.system.step(ctx)

        return self._obs(out), {}

    def step(self, action):
        self.time += 1

        # convert action dict of arrays to dict of floats for easier processing
        action_dict = {
            k: float(v[0]) if isinstance(v, np.ndarray) else float(v)
            for k, v in action.items()
        }

        ctx = self._ctx(action_dict)
        out = self.system.step(ctx)

        reward = get_simple_reward(out)

        done = self.time >= self.episode_horizon

        logger.debug(
            f"Step {self.time}: Action: {action_dict}, Output: {out}, Reward: {reward}, Done: {done}"
        )

        return self._obs(out), reward, done, False, out

    def _obs(self, out):
        return {
            "supply_demand_gap": np.array([out["supply_demand_gap"]], dtype=np.float32),
            "total_generation": np.array([out["total_generation"]], dtype=np.float32),
            "total_load": np.array([out["total_load"]], dtype=np.float32),
        }
