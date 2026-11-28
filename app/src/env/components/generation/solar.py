import numpy as np

from app.src.env.components.generation.base import BaseSolarGenerationComponent


class SolarProduction(BaseSolarGenerationComponent):
    """Half-sine daylight curve between 06:00 and 18:00, scaled down by cloud cover."""

    def available(self, time, weather: dict):
        hour = np.asarray(time) % 24
        daylight = np.maximum(0.0, np.sin((hour - 6) / 12 * np.pi))
        return self.capacity_kw * daylight * (1.0 - np.asarray(weather["cloud_cover"]))
