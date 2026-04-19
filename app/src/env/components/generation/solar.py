import numpy as np
from app.src.env.components.generation.base import BaseSolarGenerationComponent


class SolarProduction(BaseSolarGenerationComponent):
    def __init__(self, name="solar", config=None):
        super().__init__(name, config)

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        if not self.on:
            return {"power": 0.0, "source": self.name, "clean": True}

        time = ctx.get("time", 0)
        cloud = ctx.get("cloud", 0.0)

        # Solar production follows sinusoidal pattern with cloud cover reduction
        daylight = max(0, np.sin((time - 6) / 12 * np.pi))
        power = self.capacity_kw * daylight * (1 - cloud)

        return {
            "power": power,
            "source": self.name,
            "clean": True,
        }
