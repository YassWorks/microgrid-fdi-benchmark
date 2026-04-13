import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class MockCriticalLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=True)

    def load_consume(self, time: float, rng: np.random.Generator) -> float:
        """
        Generate synthetic critical load data based on time of day.
        The load follows a pattern with peaks in the morning and evening, simulating typical residential energy consumption.

        Returns: Power demand in kW
        """
        base_kw = 20.0
        evening_peak_kw = 10.0 * np.exp(-((time - 19) ** 2) / 10)
        morning_peak_kw = 5.0 * np.exp(-((time - 8) ** 2) / 10)
        noise_kw = rng.normal(0, 2)

        return max(5.0, base_kw + evening_peak_kw + morning_peak_kw + noise_kw)


class CriticalLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=True)
