import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class MockCriticalLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=True)

    def generate_load(self, time: float) -> float:
        """
        Generate synthetic load data based on time of day.
        The load follows a pattern with peaks in the morning and evening, simulating typical residential energy consumption.
        The load is influenced by a base level (=20).
        """
        base = 20
        evening_peak = 10 * np.exp(-((time - 19) ** 2) / 10)
        morning_peak = 5 * np.exp(-((time - 8) ** 2) / 10)
        noise = np.random.normal(0, 2)

        return max(5, base + evening_peak + morning_peak + noise)


class CriticalLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=True)
