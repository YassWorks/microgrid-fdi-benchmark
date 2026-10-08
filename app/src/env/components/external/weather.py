from typing import ClassVar

import numpy as np

from app.src.env.components.external.base import BaseWeatherDataComponent


class WeatherData(BaseWeatherDataComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "temperature": (-50, 60),
        "cloud_cover": (0, 1),
        "wind_speed": (0, 50),
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx["time"]
        rng = ctx["rng"]

        temperature = 20 + 10 * np.sin(2 * np.pi * time / 24) + rng.normal(0, 1)
        cloud = np.clip(rng.beta(2, 5), 0, 1)
        wind = np.clip(rng.normal(8, 2), 0, 20)

        return {
            "temperature": temperature,
            "cloud_cover": cloud,
            "wind_speed": wind,
        }
