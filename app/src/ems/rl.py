from pathlib import Path

from app.src.ems.base import BaseEMS
from app.src.rl.envs import battery_action
from app.src.rl.policy import SavedPolicy


class RLEMS(BaseEMS):
    """EMS that applies a trained SAC policy: one setpoint per battery, generators at full intensity."""

    def __init__(self, config: dict, model_path: str | Path):
        from app.src.factory import build_env

        self._env = build_env(config)  # used for its codec and battery limits only
        self._policy = SavedPolicy(model_path)

    def decide(self, observation: dict) -> dict:
        vector = self._env.codec.flatten(observation)
        return battery_action(self._env, self._policy.predict(vector))
