import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class MicrogridEnv(gym.Env):
    """Custom Gym environment for microgrid management."""

    def __init__(
        self,
        system: MicrogridSystem,
        episode_horizon: int = 100,
        max_import_kw: float = 100.0,
        max_export_kw: float = 100.0,
        initial_balance: float = 1000.0,
    ):
        super().__init__()

        self.system = system
        self.episode_horizon = episode_horizon
        self.max_import_kw = max_import_kw
        self.max_export_kw = max_export_kw
        self.balance = initial_balance
        self.np_random = np.random.default_rng()
        self.time = 0

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

        logger.info(
            f"Initialized MicrogridEnv with horizon={episode_horizon}, "
            f"max_import={max_import_kw}, max_export={max_export_kw}"
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        self.np_random = np.random.default_rng()

        ctx = self._build_step_context()
        self.system.reset(ctx)
        
        out = self.system.build_observation_from_system(ctx)

        return self.build_observation(out), {}

    def step(self, action):
        self.time += 1
        ctx = self._build_step_context()

        out = self.system.step(ctx, action)

        reward = out.get("reward", 0.0)
        truncated = self.time >= self.episode_horizon
        terminated, termination_penalty = self._termination_from_limits(out)

        self.balance += out["grid_balance_delta"]
        reward -= termination_penalty

        logger.debug(f"Step {self.time}: Reward={reward}, Done={terminated}")
        
        return self.build_observation(out), reward, terminated, truncated, out

    def _build_action_space(self) -> spaces.Dict:
        generation = self._component_names("generation")
        storage = self._component_names("storage")
        load_sinks = self._component_names("load")

        generation_sources = generation + ["grid"]
        battery_sinks = [f"{n}_charge" for n in storage]
        battery_sources = [f"{n}_discharge" for n in storage]

        all_sinks = load_sinks + battery_sinks + battery_sources + ["grid"]

        routing_sources = {
            src: spaces.Dict(
                {
                    sk: spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
                    for sk in all_sinks
                }
            )
            for src in generation_sources
        }

        setpoints = spaces.Dict(
            {
                n: spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
                for n in generation
            }
        )

        return spaces.Dict(
            {"routing": spaces.Dict(routing_sources), "setpoints": setpoints}
        )

    def _build_observation_space(self) -> spaces.Dict:
        obs_dict = {
            "time": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
            "balance": spaces.Box(0, 1e6, shape=(1,), dtype=np.float32),
            "max_import_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
            "max_export_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
        }
        for name, comp in self.system.components.items():
            obs_dict[name] = spaces.Dict({"power": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32)})
            if comp.type == "storage":
                obs_dict[name]["soc"] = spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        return spaces.Dict(obs_dict)

    def build_observation(self, out):
        obs = out.get("observation", {})
        obs.update(
            {
                "time": np.array([self.time], dtype=np.float32),
                "balance": np.array([self.balance], dtype=np.float32),
                "max_import_kw": np.array([self.max_import_kw], dtype=np.float32),
                "max_export_kw": np.array([self.max_export_kw], dtype=np.float32),
            }
        )
        return obs

    def _component_names(self, comp_type: str) -> list[str]:
        return [n for n, c in self.system.components.items() if c.type == comp_type]

    def _build_step_context(self) -> dict:
        return {"time": self.time, "rng": self.np_random}

    def _termination_from_limits(self, out: dict) -> tuple[bool, float]:
        if out["needed_import_kwh"] > self.max_import_kw:
            return True, abs(out["needed_import_kwh"] - self.max_import_kw) * 10.0
        if out["excess_export_kwh"] > self.max_export_kw:
            return True, abs(out["excess_export_kwh"] - self.max_export_kw) * 10.0
        projected_balance = self.balance + out["grid_balance_delta"]
        if projected_balance < 0:
            return True, abs(projected_balance) * 10.0
        return False, 0.0
