import numpy as np
from app.src.env.components.generation.base import BaseWindGenerationComponent


class WindProduction(BaseWindGenerationComponent):

    observation_spec = {
        "power": (0, 1e4),               # power after applying intensity, in kW
        "available_power": (0, 1e4),     # power before applying intensity, in kW
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        weather = ctx["weather"]
        wind_speed = weather["wind_speed"]

        base_power = self.capacity_kw * np.clip((wind_speed / 12) ** 3, 0, 1)

        intensity = setpoints["generation_intensity"]
        intensity = float(np.clip(intensity, 0.0, 1.0))
        power = base_power * intensity

        return {"power": power}
