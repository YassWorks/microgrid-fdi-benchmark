import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class MockFlexibleLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=False)

    def load_consume(self, time: float, rng: np.random.Generator) -> float:
        """
        Generate synthetic flexible load data based on time of day.
        Simulates shiftable loads like HVAC or EV charging that peak in the afternoon.

        Returns: Power demand in kW
        """
        base_kw = 10.0

        afternoon_peak_kw = 15.0 * np.exp(
            -((time - 14) ** 2) / 8
        )  # afternoon peak around 2 PM

        noise_kw = rng.normal(0, 1.5)

        return max(2.0, base_kw + afternoon_peak_kw + noise_kw)


class FlexibleLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=False)
