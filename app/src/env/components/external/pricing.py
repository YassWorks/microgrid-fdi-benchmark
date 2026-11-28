from typing import ClassVar

import numpy as np

from app.src.env.components.base import AR1
from app.src.env.components.external.base import BasePriceDataComponent


class PriceData(BasePriceDataComponent):
    """Time-of-use grid price in $/kWh with an additive AR(1) deviation."""

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {"price": (0, 10)}

    def __init__(self, name: str, config=None):
        super().__init__(name, config)
        self.base_price = float(self.config.get("base_price", 0.2))
        self.peak_multiplier = float(self.config.get("peak_multiplier", 2.0))
        self.floor = float(self.config.get("floor", 0.05))
        self.deviation = AR1(
            rho=self.config.get("rho", 0.7), sigma=self.config.get("sigma", 0.04)
        )

    def tariff(self, hour: float) -> float:
        """Expected price at the given hour of day."""
        peak = 18 <= hour % 24 < 23
        return self.base_price * (self.peak_multiplier if peak else 1.0)

    def reset(self, ctx: dict) -> None:
        self.deviation.reset(ctx["rng"])

    def advance(self, ctx: dict) -> None:
        self.deviation.advance(ctx["rng"])

    def observe(self, ctx: dict) -> dict:
        return {"price": max(self.floor, self.tariff(ctx["time"]) + self.deviation.x)}

    def forecast(self, reading: float, time: int, horizon: int) -> np.ndarray:
        """Expected price for hours ``time .. time + horizon - 1`` given the current reading."""
        deviation = reading - self.tariff(time)
        rho = self.deviation.rho
        return np.array(
            [
                max(self.floor, self.tariff(time + k) + rho**k * deviation)
                for k in range(horizon)
            ]
        )
