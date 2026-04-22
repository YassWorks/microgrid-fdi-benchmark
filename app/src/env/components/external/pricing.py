import numpy as np
from app.src.env.components.external.base import BasePriceDataComponent


class PriceData(BasePriceDataComponent):
    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx.get("time", 0)
        rng = ctx.get("rng", np.random.default_rng())

        base_price = 0.2
        if 18 <= time < 23:
            base_price *= 1.5

        price = base_price + rng.normal(0, 0.05)
        price = max(0.1, price)

        return {
            "power": 0.0,
            "price": price,
        }
