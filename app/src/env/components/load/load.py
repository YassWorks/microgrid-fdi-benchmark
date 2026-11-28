from typing import ClassVar

import numpy as np

from app.src.env.components.base import AR1
from app.src.env.components.load.base import BaseLoadComponent


class LoadComponent(BaseLoadComponent):
    """
    Uncontrollable demand: a fixed daily profile times ``1 + deviation``. The
    deviation is an AR(1) process, so a high-demand hour tends to be followed
    by another one.
    """

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {"power": (0, 1e4)}

    def __init__(self, name: str, config=None):
        super().__init__(name, config=config)
        self.scale = float(self.config.get("scale", 1.0))
        self.deviation = AR1(
            rho=self.config.get("rho", 0.8), sigma=self.config.get("sigma", 0.08)
        )
        self.demand = 0.0

    def profile(self, hour: float) -> float:
        """Expected demand in kW at the given hour of day."""
        hour = hour % 24
        return self.scale * (
            20.0
            + 10.0 * np.exp(-((hour - 19) ** 2) / 10)
            + 5.0 * np.exp(-((hour - 8) ** 2) / 10)
            + 15.0 * np.exp(-((hour - 14) ** 2) / 8)
        )

    def reset(self, ctx: dict) -> None:
        self.deviation.reset(ctx["rng"])
        self._update(ctx)

    def advance(self, ctx: dict) -> None:
        self.deviation.advance(ctx["rng"])
        self._update(ctx)

    def _update(self, ctx: dict) -> None:
        self.demand = max(0.0, self.profile(ctx["time"]) * (1.0 + self.deviation.x))

    def observe(self, ctx: dict) -> dict:
        return {"power": self.demand}

    def step(self, ctx: dict, setpoints: dict) -> dict:
        return {"power": self.demand}

    def forecast(self, reading: float, time: int, horizon: int) -> np.ndarray:
        """Expected demand for hours ``time .. time + horizon - 1`` given the current reading."""
        deviation = reading / max(self.profile(time), 1e-9) - 1.0
        rho = self.deviation.rho
        return np.array(
            [
                max(0.0, self.profile(time + k) * (1.0 + rho**k * deviation))
                for k in range(horizon)
            ]
        )
