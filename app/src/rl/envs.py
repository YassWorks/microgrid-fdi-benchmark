from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.src.attacks.base import BaseAttacker
from app.src.ems.base import BaseEMS
from app.src.env.microgrid import MicrogridEnv


def battery_action(env: MicrogridEnv, vector: np.ndarray) -> dict:
    """Map one value in [-1, 1] per battery to its power setpoint; generators stay at full intensity."""
    vector = np.clip(np.asarray(vector, dtype=np.float32).reshape(-1), -1.0, 1.0)
    action = {}
    batteries = [c for c in env.system.components.values() if c.type == "storage"]
    for comp, value in zip(batteries, vector, strict=True):
        limit = comp.max_discharge_kw if value > 0 else comp.max_charge_kw
        action[comp.name] = {"p_set": np.array([value * limit], dtype=np.float32)}
    return action


def battery_count(env: MicrogridEnv) -> int:
    return sum(1 for c in env.system.components.values() if c.type == "storage")


class ControlEnv(gym.Env):
    """
    Controller training view of a MicrogridEnv: flat observation vector in
    ``codec`` order, one action in [-1, 1] per battery, reward = minus cost.

    With ``relative`` the cost of the same hour with idle batteries is
    subtracted. That part depends on weather, load and price only, so the best
    policy stays the same and the reward has far less noise.
    """

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(self, env: MicrogridEnv, relative: bool = False):
        self.env = env
        self.relative = relative
        self.observation_space = spaces.Box(
            env.codec.low, env.codec.high, dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, (battery_count(env),), np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.env.codec.flatten(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(
            battery_action(self.env, action)
        )
        if self.relative:
            reward += info["idle_cost"]
        return self.env.codec.flatten(obs), reward, terminated, truncated, {}


class _Puppet(BaseAttacker):
    """Attacker whose direction is set from outside before each observation."""

    def __init__(self, epsilon: float, size: int):
        super().__init__(epsilon)
        self.next_direction = np.zeros(size, dtype=np.float32)

    def direction(self, true_vector: np.ndarray) -> np.ndarray:
        return self.next_direction


class AttackEnv(gym.Env):
    """
    Attacker training view: a clean MicrogridEnv plus a frozen victim EMS.

    Observation: the true readings as a flat vector. Action: one value in
    [-1, 1] per sensor reading (the relative error, in units of ``epsilon``).
    Each step falsifies the current readings, lets the victim act on them and
    returns the victim's hourly cost as the reward, relative to idle batteries
    with ``relative`` (see ``ControlEnv``).
    """

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        env: MicrogridEnv,
        victim: BaseEMS,
        epsilon: float,
        relative: bool = False,
    ):
        if env.attacker is not None:
            raise ValueError("AttackEnv needs an env without an attacker")
        self.env = env
        self.victim = victim
        self.relative = relative
        self._puppet = _Puppet(epsilon, len(env.codec.sensor_idx))
        self._puppet.bind(env.codec)

        self.observation_space = spaces.Box(
            env.codec.low, env.codec.high, dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, (len(env.codec.sensor_idx),), np.float32
        )

    def reset(self, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        self.victim.reset()
        return self.env.true_observation, info

    def step(self, action):
        self._puppet.next_direction = np.asarray(action, dtype=np.float32).reshape(-1)
        attacked = self._puppet.perturb(self.env.true_observation)
        victim_action = self.victim.decide(self.env.codec.unflatten(attacked))
        _, reward, terminated, truncated, info = self.env.step(victim_action)
        if self.relative:
            reward += info["idle_cost"]
        return self.env.true_observation, -reward, terminated, truncated, {}
