import numpy as np
from app.src.env.components.external.base import BasePriceDataComponent


class PriceData(BasePriceDataComponent):
    def __init__(self, name="price", config=None):
        super().__init__(name, config)

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        time = ctx.get("time", 0)
        rng = ctx.get("rng", np.random.default_rng())
        
        # Generate synthetic electricity price based on time of day
        peak = time in range(18, 23)
        base_price = 0.2
        if peak:
            base_price *= 1.5
        
        price = base_price + rng.normal(0, 0.05)
        price = max(0.1, price)
        
        return {
            "power": 0.0,
            "source": self.name,
            "price": price,
        }
