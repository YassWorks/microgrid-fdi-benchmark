import numpy as np
from app.src.env.components.generation.base import BaseWindGenerationComponent


class WindProduction(BaseWindGenerationComponent):
    def __init__(self, name="wind", config=None):
        super().__init__(name, config)
        self.wind_speed = self.config.get("wind_speed", 5.0)

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        if not self.on:
            return {"power": 0.0, "source": self.name, "clean": True}

        wind_speed = ctx.get("wind_speed", self.wind_speed)
        
        # Wind production cubic relationship with speed
        power = self.capacity_kw * np.clip((wind_speed / 12) ** 3, 0, 1)

        return {
            "power": power,
            "source": self.name,
            "clean": True,
        }