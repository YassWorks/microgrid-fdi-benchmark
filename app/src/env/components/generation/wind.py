import numpy as np

from app.src.env.components.generation.base import BaseWindGenerationComponent


class WindProduction(BaseWindGenerationComponent):
    """Cubic power curve that reaches rated capacity at ``rated_wind_speed`` m/s."""

    def __init__(self, name: str, config=None):
        super().__init__(name, config)
        self.rated_wind_speed = float(self.config.get("rated_wind_speed", 12.0))

    def available(self, time, weather: dict):
        ratio = np.asarray(weather["wind_speed"]) / self.rated_wind_speed
        return self.capacity_kw * np.clip(ratio**3, 0.0, 1.0)
