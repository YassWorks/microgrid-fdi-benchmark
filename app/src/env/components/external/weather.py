from typing import ClassVar

import numpy as np

from app.src.env.components.base import AR1
from app.src.env.components.external.base import BaseWeatherDataComponent


class WeatherData(BaseWeatherDataComponent):
    """Cloud cover and wind speed, each a clipped AR(1) process around its mean."""

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "cloud_cover": (0, 1),
        "wind_speed": (0, 20),
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, config)
        rho = self.config.get("rho", 0.9)
        self.cloud_mean = float(self.config.get("cloud_mean", 0.3))
        self.wind_mean = float(self.config.get("wind_mean", 8.0))
        self._cloud = AR1(rho, self.config.get("cloud_sigma", 0.2))
        self._wind = AR1(rho, self.config.get("wind_sigma", 2.0))
        self.deviations = (self._cloud, self._wind)

    def reset(self, ctx: dict) -> None:
        self._cloud.reset(ctx["rng"])
        self._wind.reset(ctx["rng"])

    def advance(self, ctx: dict) -> None:
        self._cloud.advance(ctx["rng"])
        self._wind.advance(ctx["rng"])

    def observe(self, ctx: dict) -> dict:
        return {
            "cloud_cover": float(np.clip(self.cloud_mean + self._cloud.x, 0.0, 1.0)),
            "wind_speed": float(np.clip(self.wind_mean + self._wind.x, 0.0, 20.0)),
        }

    def forecast(self, reading: dict, horizon: int) -> dict[str, np.ndarray]:
        """Expected cloud cover and wind speed for the next ``horizon`` hours, starting now."""
        decay = self._cloud.rho ** np.arange(horizon)
        cloud = self.cloud_mean + decay * (reading["cloud_cover"] - self.cloud_mean)
        wind = self.wind_mean + decay * (reading["wind_speed"] - self.wind_mean)
        return {
            "cloud_cover": np.clip(cloud, 0.0, 1.0),
            "wind_speed": np.clip(wind, 0.0, 20.0),
        }
