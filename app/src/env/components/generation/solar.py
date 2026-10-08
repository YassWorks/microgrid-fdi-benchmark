from typing import ClassVar

import numpy as np

from app.src.env.components.generation.base import BaseSolarGenerationComponent


class SolarProduction(BaseSolarGenerationComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "power": (0, 1e4),
        "available_power": (0, 1e4),
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx["time"]
        weather = ctx["weather"]
        cloud = weather["cloud_cover"]

        daylight = max(0, np.sin((time - 6) / 12 * np.pi))
        available_power = self.capacity_kw * daylight * (1 - cloud)

        intensity = float(setpoints["intensity"])
        intensity = float(np.clip(intensity, 0.0, 1.0))
        power = available_power * intensity

        return {
            "power": power,
            "available_power": available_power,
        }
