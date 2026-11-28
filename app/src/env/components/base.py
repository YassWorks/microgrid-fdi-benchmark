from typing import ClassVar

import numpy as np


class AR1:
    """Zero-mean AR(1) process with stationary standard deviation ``sigma``."""

    def __init__(self, rho: float, sigma: float):
        if not 0.0 <= rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        self.rho = float(rho)
        self.sigma = float(sigma)
        self.x = 0.0

    def reset(self, rng: np.random.Generator) -> None:
        self.x = float(rng.normal(0.0, self.sigma))

    def advance(self, rng: np.random.Generator) -> None:
        innovation = self.sigma * np.sqrt(1.0 - self.rho**2) * rng.normal()
        self.x = self.rho * self.x + float(innovation)


class BaseComponent:
    """
    One device or data source on the bus.

    ``observation_spec`` lists the sensor readings the component exposes to the
    EMS as ``{key: (low, high)}``. ``reset`` draws the state for hour 0,
    ``advance`` moves it to the next hour, ``observe`` returns the readings for
    the current hour and ``step`` applies the EMS setpoints for that hour.
    """

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {}

    def __init__(self, name: str, type: str, config: dict | None = None):
        self.name = name
        self.type = type
        self.config = config or {}

    def reset(self, ctx: dict) -> None:
        return None

    def advance(self, ctx: dict) -> None:
        return None

    def observe(self, ctx: dict) -> dict:
        return {}

    def step(self, ctx: dict, setpoints: dict) -> dict:
        raise NotImplementedError
