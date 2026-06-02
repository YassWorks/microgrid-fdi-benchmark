from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.rl.wrappers.action_smoothing_wrapper import (
    MicrogridActionSmoothingWrapper,
)
from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper

from app.src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class PolicyPredictionSummary:
    source_label: str = "EMS"
    model_name: str | None = None
    generation_targets: tuple[tuple[str, float], ...] = ()
    storage_targets: tuple[tuple[str, float], ...] = ()
    grid_targets: tuple[tuple[str, float], ...] = ()
    note: str = ""


@dataclass(slots=True)
class PolicyPrediction:
    normalized_observation: np.ndarray
    action_vector: np.ndarray
    action_dict: dict[str, Any]
    summary: PolicyPredictionSummary


class SacPolicyAdapter:
    """Adapter to use a stable-baselines3 SAC model for inference in the microgrid environment."""

    def __init__(self, model: Any, model_path: Path):
        self.model = model
        self.model_name = model_path.stem
        self._obs_wrapper: MicrogridObsWrapper | None = None
        self._smoothing_wrapper: MicrogridActionSmoothingWrapper | None = None
        self._action_wrapper: MicrogridActionWrapper | None = None
        self._vec_env: VecNormalize | None = None

    @classmethod
    def load(cls, model_path: str | Path) -> "SacPolicyAdapter":
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        model = SAC.load(str(path))
        logger.info(f"Loaded SAC model from {path}")
        return cls(model=model, model_path=path)

    def bind_env(
        self,
        env,
        vec_normalize_path: str | Path,
        env_training: bool = False,
        norm_reward: bool = False,
    ) -> None:
        """Build the inference pipeline to bind wrappers and normalized vec"""

        action_wrapper = MicrogridActionWrapper(env)
        smoothing_wrapper = MicrogridActionSmoothingWrapper(action_wrapper)
        obs_wrapper = MicrogridObsWrapper(smoothing_wrapper)

        self._action_wrapper = action_wrapper
        self._smoothing_wrapper = smoothing_wrapper
        self._obs_wrapper = obs_wrapper

        vec_env = DummyVecEnv([lambda: obs_wrapper])

        vec_normalize_path = Path(vec_normalize_path)

        if not vec_normalize_path.exists():
            raise FileNotFoundError(
                f"VecNormalize file not found: {vec_normalize_path}"
            )

        vec_env = VecNormalize.load(str(vec_normalize_path), vec_env)

        vec_env.training = env_training
        vec_env.norm_reward = norm_reward

        self._vec_env = vec_env

    def reset(self) -> None:
        if self._smoothing_wrapper is not None:
            self._smoothing_wrapper.reset_state()

    def predict(
        self, observation: dict, deterministic: bool = True
    ) -> PolicyPrediction:
        if self._obs_wrapper is None or self._action_wrapper is None:
            raise RuntimeError(
                "Policy adapter must be bound to an environment before prediction."
            )

        flat_obs = self._obs_wrapper.observation(observation)

        flat_obs = np.expand_dims(flat_obs, axis=0)

        normalized_obs = self._vec_env.normalize_obs(flat_obs)

        action_vector, _ = self.model.predict(
            normalized_obs,
            deterministic=deterministic,
        )

        action_vector = np.asarray(
            action_vector,
            dtype=np.float32,
        ).reshape(-1)

        smoothed_action_vector = self._smoothing_wrapper.action(action_vector)
        action_dict = self._action_wrapper.action(smoothed_action_vector)
        return PolicyPrediction(
            normalized_observation=normalized_obs,
            action_vector=action_vector,
            action_dict=action_dict,
            summary=self._build_summary(action_dict),
        )

    def _build_summary(self, action_dict: dict[str, Any]) -> PolicyPredictionSummary:
        generation_targets = []
        storage_targets = []
        grid_targets = []

        for comp_name, setpoints in action_dict.items():
            if not isinstance(setpoints, dict):
                continue
            for key, value in setpoints.items():
                val = self._to_float(value)
                if comp_name == "grid":
                    grid_targets.append((comp_name, val))
                elif key == "intensity":
                    generation_targets.append((comp_name, val))
                elif key == "p_set":
                    storage_targets.append((comp_name, val))

        generation_targets.sort(key=lambda item: item[0])
        storage_targets.sort(key=lambda item: item[0])
        grid_targets.sort(key=lambda item: item[0])

        return PolicyPredictionSummary(
            source_label="MODEL",
            model_name=self.model_name,
            generation_targets=tuple(generation_targets),
            storage_targets=tuple(storage_targets),
            grid_targets=tuple(grid_targets),
            note="Deterministic SAC inference",
        )

    @staticmethod
    def _to_float(value: Any) -> float:
        if isinstance(value, np.ndarray):
            return float(value[0])
        return float(value)
