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

    ``render_options`` are keyword arguments of ``MicrogridRenderer`` (caption,
    theme, window size).
    """

    metadata: ClassVar[dict] = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 60,
    }

    def __init__(
        self,
        system: MicrogridSystem,
        episode_horizon: int = 720,
        attacker: BaseAttacker | None = None,
        render_mode: str | None = None,
        render_options: dict | None = None,
    ):
        super().__init__()

        self.system = system
        self.episode_horizon = int(episode_horizon)
        self.attacker = attacker
        self.render_mode = render_mode
        self.render_options = render_options or {}
        self.renderer = None

        self.time = 0
        self.cumulative_cost = 0.0
        self.true_observation: np.ndarray | None = None
        self._seen_observation: dict = {}

        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()
        self.codec = ObsCodec(self.observation_space)
        if self.attacker is not None:
            self.attacker.bind(self.codec)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        self.cumulative_cost = 0.0

        self.system.reset(self._context())
        if self.attacker is not None:
            self.attacker.reset(seed)

        if self.renderer is not None:
            self.renderer.reset_episode()

        return self._observe(), {}

    def step(self, action):
        hour = self.time
        # What this action was based on: the real readings and the ones the EMS saw
        real, seen = self.true_observation, self._seen_observation

        out = self.system.step(self._context(), action)
        self.cumulative_cost += out["cost"]

        self.time += 1
        self.system.advance(self._context())
        obs = self._observe()

        out["observation"] = obs
        out["true_observation"] = self.true_observation

        if self.render_mode is not None:
            readings = (self.codec.unflatten(real), seen)
            renderer = self._get_renderer()
            renderer.update(action, out, hour, -self.cumulative_cost, readings)
            if self.render_mode == "human":
                renderer.play()

        truncated = self.time >= self.episode_horizon
        return obs, -float(out["cost"]), False, truncated, out

    def render(self):
        """The last dispatched hour as an RGB array, or drawn to the window in ``human`` mode."""
        if self.render_mode is None:
            return None
        return self._get_renderer().render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # --- Helpers

    def _get_renderer(self):
        if self.renderer is None:
            from app.src.env.rendering.renderer import MicrogridRenderer

            self.renderer = MicrogridRenderer(
                self.system.components,
                self.render_mode,
                grid_limits=(self.system.max_import_kw, self.system.max_export_kw),
                **self.render_options,
            )
        return self.renderer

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
        self._seen_observation = self.codec.unflatten(vector)
        return self._seen_observation

    def _context(self) -> dict:
        return {"time": self.time, "rng": self.np_random, "dt_hours": 1.0}
