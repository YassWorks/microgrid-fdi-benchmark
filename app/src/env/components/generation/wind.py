from typing import ClassVar

import numpy as np

from app.src.env.components.generation.base import BaseWindGenerationComponent


class WindProduction(BaseWindGenerationComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "power": (0, 1e4),
        "available_power": (0, 1e4),
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        weather = ctx["weather"]
        wind_speed = weather["wind_speed"]

        available_power = self.capacity_kw * np.clip((wind_speed / 12) ** 3, 0, 1)

        intensity = float(setpoints["intensity"])
        intensity = float(np.clip(intensity, 0.0, 1.0))
        power = available_power * intensity

        return {
            "power": power,
            "available_power": available_power,
        }
