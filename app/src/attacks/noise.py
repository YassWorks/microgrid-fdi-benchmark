import numpy as np

from app.src.attacks.base import BaseAttacker


class NoiseAttacker(BaseAttacker):
    def __init__(
        self, enabled_surfaces: list[str] | None = None, intensity: float = 0.01
    ):
        super().__init__(enabled_surfaces)
        self._intensity = intensity
        self._rng = np.random.default_rng()

    def attack_action(self, ctx: dict, action: dict) -> dict:
        if "action" not in self._enabled:
            return action
        return self._apply_noise(action)

    def attack_results(self, results: dict, components: dict, ctx: dict) -> dict:
        if "results" not in self._enabled:
            return results
        return self._apply_noise(results)

    def attack_observation(self, obs: dict) -> dict:
        if "observation" not in self._enabled:
            return obs
        return self._apply_noise(obs)

    def _apply_noise(self, value):
        if isinstance(value, np.ndarray):
            scale = np.maximum(np.abs(value), 1.0)
            noise = (
                self._rng.normal(0, self._intensity, size=value.shape).astype(
                    value.dtype
                )
                * scale
            )
            return (value + noise).astype(value.dtype)
        if isinstance(value, dict):
            return {k: self._apply_noise(v) for k, v in value.items()}
        if isinstance(value, (int, float)):
            scale = max(abs(value), 1.0)
            return value + float(self._rng.normal(0, self._intensity)) * scale
        return value
