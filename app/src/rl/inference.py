from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper
from app.src.visualization.pygame_dashboard.models import PolicyPredictionSummary

DEFAULT_MODEL_BASENAME = "sac_microgrid"


def resolve_model_path(model_path: str | Path | None = None) -> Path | None:
    if model_path is None:
        candidates = [
            Path(DEFAULT_MODEL_BASENAME),
            Path(f"{DEFAULT_MODEL_BASENAME}.zip"),
        ]
    else:
        requested = Path(model_path)
        candidates = [requested]
        if requested.suffix != ".zip":
            candidates.append(requested.with_suffix(".zip"))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@dataclass(slots=True)
class PolicyPrediction:
    action_vector: np.ndarray
    action_dict: dict[str, Any]
    summary: PolicyPredictionSummary


class SacPolicyAdapter:
    def __init__(self, model: Any, model_path: Path):
        self.model = model
        self.model_path = model_path
        self.model_name = model_path.stem
        self._obs_wrapper: MicrogridObsWrapper | None = None
        self._action_wrapper: MicrogridActionWrapper | None = None

    @classmethod
    def load(cls, model_path: str | Path | None = None) -> "SacPolicyAdapter":
        resolved_path = resolve_model_path(model_path)
        if resolved_path is None:
            requested = str(model_path or DEFAULT_MODEL_BASENAME)
            raise FileNotFoundError(f"Could not find SAC model at '{requested}'.")

        try:
            from stable_baselines3 import SAC
        except ImportError as exc:
            raise ImportError(
                "stable-baselines3 is required for model mode. Install it in your Python environment."
            ) from exc

        model = SAC.load(str(resolved_path))
        return cls(model=model, model_path=resolved_path)

    def bind_env(self, env) -> None:
        self._obs_wrapper = MicrogridObsWrapper(env)
        self._action_wrapper = MicrogridActionWrapper(env)

    def predict(
        self, observation: dict, deterministic: bool = True
    ) -> PolicyPrediction:
        if self._obs_wrapper is None or self._action_wrapper is None:
            raise RuntimeError(
                "Policy adapter must be bound to an environment before prediction."
            )

        flat_obs = self._obs_wrapper.observation(observation)
        action_vector, _ = self.model.predict(flat_obs, deterministic=deterministic)
        action_vector = np.asarray(action_vector, dtype=np.float32).reshape(-1)
        action_dict = self._action_wrapper.action(action_vector)
        return PolicyPrediction(
            action_vector=action_vector,
            action_dict=action_dict,
            summary=self._build_summary(action_dict),
        )

    def _build_summary(self, action_dict: dict[str, Any]) -> PolicyPredictionSummary:
        setpoints = action_dict.get("setpoints", {})
        routing = action_dict.get("routing", {})

        generation_targets: list[tuple[str, float]] = []
        storage_targets: list[tuple[str, float]] = []
        routing_targets: list[str] = []

        for name, data in setpoints.items():
            if not isinstance(data, dict):
                continue
            if "generation_intensity" in data:
                generation_targets.append(
                    (name, self._to_float(data["generation_intensity"]))
                )
            elif "discharge_power" in data or "charge_power" in data:
                discharge = self._to_float(data.get("discharge_power", 0.0))
                charge = self._to_float(data.get("charge_power", 0.0))
                storage_targets.append((name, discharge - charge))

        for source, targets in routing.items():
            if not isinstance(targets, dict):
                continue
            active = [
                (sink, self._to_float(weight))
                for sink, weight in targets.items()
                if self._to_float(weight) > 0.2
            ]
            if active:
                active.sort(key=lambda item: item[1], reverse=True)
                sink, weight = active[0]
                routing_targets.append(f"{source} -> {sink} ({weight:.2f})")

        generation_targets.sort(key=lambda item: item[0])
        storage_targets.sort(key=lambda item: item[0])

        return PolicyPredictionSummary(
            source_label="MODEL",
            model_name=self.model_name,
            generation_targets=tuple(generation_targets),
            storage_targets=tuple(storage_targets),
            routing_targets=tuple(routing_targets[:4]),
            note="Deterministic SAC inference",
        )

    def _to_float(self, value: Any) -> float:
        if hasattr(value, "item"):
            value = value.item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
