import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class CriticalLoadComponent(BaseLoadComponent):
    def __init__(self, name="critical_load", config=None):
        super().__init__(name, config=config)
        if self.config.get("is_critical") is None:
            self.config["is_critical"] = True

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        time = ctx.get("time", 0)
        rng = ctx.get("rng", np.random.default_rng())
        
        # Generate synthetic critical load
        base_kw = 20.0
        evening_peak_kw = 10.0 * np.exp(-((time - 19) ** 2) / 10)
        morning_peak_kw = 5.0 * np.exp(-((time - 8) ** 2) / 10)
        noise_kw = rng.normal(0, 2)
        
        power = -max(5.0, base_kw + evening_peak_kw + morning_peak_kw + noise_kw)
        
        return {
            "power": power,
            "source": self.name,
            "is_critical": True,
        }