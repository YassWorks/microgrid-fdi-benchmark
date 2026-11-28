from typing import ClassVar

import numpy as np

from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent):
    """
    Renewable generator. ``available(time, weather)`` is the weather-limited
    output in kW; the EMS setpoint ``intensity`` in [0, 1] scales it down.
    """

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "available_power": (0, 1e4)
    }

    def __init__(self, name: str, config=None):
        super().__init__(name, type="generation", config=config)
        capacity_kw = self.config["capacity_kw"]

        if capacity_kw <= 0:
            raise ValueError("capacity_kw must be > 0")

        self.capacity_kw = float(capacity_kw)

    def available(self, time, weather: dict):
        """Available power in kW; accepts scalars or arrays of hours and weather values."""
        raise NotImplementedError

    def observe(self, ctx: dict) -> dict:
        return {"available_power": float(self.available(ctx["time"], ctx["weather"]))}

    def step(self, ctx: dict, setpoints: dict) -> dict:
        available_power = float(self.available(ctx["time"], ctx["weather"]))
        intensity = float(np.clip(float(setpoints["intensity"]), 0.0, 1.0))
        return {
            "power": available_power * intensity,
            "available_power": available_power,
        }


class BaseSolarGenerationComponent(BaseGenerationComponent):
    pass


class BaseWindGenerationComponent(BaseGenerationComponent):
    pass
