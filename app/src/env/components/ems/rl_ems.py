from pathlib import Path

from app.src.env.components.ems.base import BaseEMS
from app.src.rl.inference import SacPolicyAdapter


class RLEMS(BaseEMS):
    """Reinforcement Learning-based EMS that delegates decisions to a trained SAC model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        vec_normalize_path: str | Path | None = None,
        env_training: bool = False,
        norm_reward: bool = False,
    ):
        self._model_path = model_path
        self._vec_normalize_path = vec_normalize_path
        self._env_training = env_training
        self._norm_reward = norm_reward
        self._adapter = None
        self._bound = False

    def bind_env(self, env) -> None:
        self._adapter = SacPolicyAdapter.load(self._model_path)
        self._adapter.bind_env(
            env,
            vec_normalize_path=self._vec_normalize_path,
            env_training=self._env_training,
            norm_reward=self._norm_reward,
        )
        self._bound = True

    def reset(self) -> None:
        if self._adapter is not None:
            self._adapter.reset()

    def decide(self, observation: dict) -> dict:
        if not self._bound or self._adapter is None:
            raise RuntimeError(
                "RLEMS must be bound to an environment via bind_env() before calling decide()."
            )
        prediction = self._adapter.predict(observation)
        return prediction.action_dict
