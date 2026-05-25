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
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.np_random = np.random.default_rng()
        self.time = 0

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

        logger.info(
            f"Initialized MicrogridEnv with horizon={episode_horizon}, "
            f"max_import={max_import_kw}, max_export={max_export_kw}, "
            f"initial_balance={initial_balance}"
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        self.balance = self.initial_balance

        ctx = self._build_step_context()
        self.system.reset(ctx)

        obs = self.system.build_observation(ctx)
        return obs, {}

    def step(self, action):
        self.time += 1
        ctx = self._build_step_context()

        out = self.system.step(ctx, action)

        reward = out["reward"]
        truncated = self.time >= self.episode_horizon
        terminated, termination_penalty = self._termination_from_limits(out)

        self.balance += out["grid_financial_delta"]
        reward -= termination_penalty

        logger.debug(f"Step {self.time}: Reward={reward}, Done={terminated}")

        return out["observation"], reward, terminated, truncated, {}

    # --- Action space ---

    def _build_action_space(self) -> spaces.Dict:
        generation = self._component_names("generation")
        storage = self._component_names("storage")
        load_sinks = self._component_names("load")

        battery_charge_sinks = [f"{n}_charge" for n in storage]
        battery_discharge_sources = [f"{n}_discharge" for n in storage]

        energy_sources = generation + battery_discharge_sources + ["grid_import"]
        energy_sinks = load_sinks + battery_charge_sinks + ["grid_export"]

        routing = spaces.Dict(
            {
                src: spaces.Dict(
                    {
                        sink: spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
                        for sink in energy_sinks if sink != src  # no self-routing for batteries
                    }
                )
                for src in energy_sources
            }
        )

        setpoints = spaces.Dict(
            {n: spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32) for n in generation}  # intensities
        )

        return spaces.Dict(
            {
                "routing": routing,
                "setpoints": setpoints,
            }
        )

    # --- Observation space ---

    def _build_observation_space(self) -> spaces.Dict:
        obs_dict = {
            "time_of_day_sin": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            "time_of_day_cos": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            "balance": spaces.Box(-1e6, 1e6, shape=(1,), dtype=np.float32),
            "max_import_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
            "max_export_kw": spaces.Box(0, 1e4, shape=(1,), dtype=np.float32),
        }
        # consume component-specific observations from their classes
        for name, comp in self.system.components.items():
            spec = comp.observation_spec
            obs_dict[name] = spaces.Dict(
                {
                    key: spaces.Box(low, high, shape=(1,), dtype=np.float32)
                    for key, (low, high) in spec.items()
                }
            )
        return spaces.Dict(obs_dict)

    # --- Helpers ---

    def _build_step_context(self) -> dict:
        return {"time": self.time, "rng": self.np_random}

    def _termination_from_limits(self, out: dict) -> tuple[bool, float]:
        if out["needed_import_kwh"] > self.max_import_kw:
            return True, abs(out["needed_import_kwh"] - self.max_import_kw) * 10.0
        if out["excess_export_kwh"] > self.max_export_kw:
            return True, abs(out["excess_export_kwh"] - self.max_export_kw) * 10.0
        projected_balance = self.balance + out["grid_financial_delta"]
        if projected_balance < 0:
            return True, abs(projected_balance) * 10.0
        return False, 0.0
