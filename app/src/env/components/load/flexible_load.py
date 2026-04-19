import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class FlexibleLoadComponent(BaseLoadComponent):
    def __init__(self, name="flexible_load", config=None):
        super().__init__(name, config=config)
        if self.config.get("is_critical") is None:
            self.config["is_critical"] = False

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        time = ctx.get("time", 0)
        rng = ctx.get("rng", np.random.default_rng())
        
        # Generate synthetic flexible load
        base_kw = 10.0
        afternoon_peak_kw = 15.0 * np.exp(-((time - 14) ** 2) / 8)
        noise_kw = rng.normal(0, 1.5)
        
        power = -max(2.0, base_kw + afternoon_peak_kw + noise_kw)
        
        return {
            "power": power,
            "source": self.name,
            "is_critical": False,
        }
