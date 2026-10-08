from typing import ClassVar

from app.src.env.components.external.base import BasePriceDataComponent


class PriceData(BasePriceDataComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {"price": (0, 1e3)}

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx["time"] % 24
        rng = ctx["rng"]

        base_price = 0.2
        if 18 <= time < 23:
            base_price *= 2

        price = base_price + rng.normal(0, 0.05)
        price = max(0.1, price)

        return {
            "price": price,
        }
