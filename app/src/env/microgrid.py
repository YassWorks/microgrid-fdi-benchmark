from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.attacks.base import BaseAttacker
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.obs_codec import ObsCodec


class MicrogridEnv(gym.Env):
    """
    Hourly microgrid dispatch as a Gymnasium environment.

    Each step is one hour. The observation holds the sensor readings for the
    hour about to be dispatched (load, available generation, weather, price,
    battery state of charge) plus the clock. The action sets generation
    intensity and battery power for that hour. The reward is minus the hourly
    cost in $. Episodes never terminate early; they are truncated after
    ``episode_horizon`` hours.

    With an attacker, the returned observation is the falsified one and
    ``info["true_observation"]`` (and ``true_observation`` after reset) holds
    the real readings as a flat vector in ``codec`` order.
    """

    metadata: ClassVar[dict] = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        system: MicrogridSystem,
        episode_horizon: int = 720,
        attacker: BaseAttacker | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.system = system
        self.episode_horizon = int(episode_horizon)
        self.attacker = attacker
        self.render_mode = render_mode
        self.renderer = None

        self.time = 0
        self.cumulative_cost = 0.0
        self.true_observation: np.ndarray | None = None
        self._last_action: dict = {}
        self._last_output: dict = {}

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()
        self.codec = ObsCodec(self.observation_space)
        if self.attacker is not None:
            self.attacker.bind(self.codec)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        self.cumulative_cost = 0.0
        self._last_action = {}
        self._last_output = {}

        self.system.reset(self._context())
        if self.attacker is not None:
            self.attacker.reset(seed)

        if self.renderer is not None:
            self.renderer.reset_episode()

        return self._observe(), {}

    def step(self, action):
        out = self.system.step(self._context(), action)
        self.cumulative_cost += out["cost"]

        self.time += 1
        self.system.advance(self._context())
        obs = self._observe()

        out["observation"] = obs
        out["true_observation"] = self.true_observation
        self._last_action = action
        self._last_output = out

        if self.render_mode is not None:
            self.render()

        truncated = self.time >= self.episode_horizon
        return obs, -float(out["cost"]), False, truncated, out

    def render(self):
        if self.render_mode is None:
            return None
        if self.renderer is None:
            from app.src.env.rendering.renderer import MicrogridRenderer

            self.renderer = MicrogridRenderer(self.system.components, self.render_mode)
        self.renderer.update(
            self._last_action, self._last_output, self.time, -self.cumulative_cost
        )
        self.renderer.process_events()
        frame = self.renderer.render()
        self.renderer.sleep()
        return frame

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # --- Helpers

    def _build_action_space(self) -> spaces.Dict:
        """
        One setpoint per controllable device.

        * Generation: ``intensity`` in [0, 1] (fraction of available power)
        * Storage:    ``p_set`` in [-max_charge, +max_discharge] kW
                      (positive = discharge, negative = charge)
        """
        action_dict: dict[str, spaces.Space] = {}
        for name, comp in self.system.components.items():
            if comp.type == "generation":
                action_dict[name] = spaces.Dict(
                    {"intensity": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)}
                )
            elif comp.type == "storage":
                action_dict[name] = spaces.Dict(
                    {
                        "p_set": spaces.Box(
                            -float(comp.max_charge_kw),
                            float(comp.max_discharge_kw),
                            shape=(1,),
                            dtype=np.float32,
                        )
                    }
                )
        return spaces.Dict(action_dict)

    def _build_observation_space(self) -> spaces.Dict:
        obs_dict: dict[str, spaces.Space] = {
            "hour_sin": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            "hour_cos": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
        }
        for name, comp in self.system.components.items():
            if not comp.observation_spec:
                continue
            obs_dict[name] = spaces.Dict(
                {
                    key: spaces.Box(low, high, shape=(1,), dtype=np.float32)
                    for key, (low, high) in comp.observation_spec.items()
                }
            )
        return spaces.Dict(obs_dict)

    def _observe(self) -> dict:
        angle = 2 * np.pi * (self.time % 24) / 24
        readings = self.system.observe(self._context())
        readings["hour_sin"] = np.sin(angle)
        readings["hour_cos"] = np.cos(angle)

        vector = self.codec.flatten(readings)
        self.true_observation = vector
        if self.attacker is not None:
            vector = self.attacker.perturb(vector)
        return self.codec.unflatten(vector)

    def _context(self) -> dict:
        return {"time": self.time, "rng": self.np_random, "dt_hours": 1.0}
