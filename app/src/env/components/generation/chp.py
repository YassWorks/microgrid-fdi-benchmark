import numpy as np

from app.src.env.components.generation.base import BaseCHPGenerationComponent


class CHPProduction(BaseCHPGenerationComponent):
    def __init__(self, name="chp", config=None):
        super().__init__(name, config)

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        if not self.on:
            return {"power": 0.0, "source": self.name, "clean": False}

        action = ctx.get("action", {}).get(self.name, 0.0)
        power = action * self.capacity_kw

        return {
            "power": power,
            "source": self.name,
            "clean": False,
        }
