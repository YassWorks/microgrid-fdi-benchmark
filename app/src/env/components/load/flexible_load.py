import numpy as np
from app.src.env.components.load.base import BaseLoadComponent


class MockFlexibleLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=False)

    def generate_load(self, time: float) -> float:
        """
        Generate synthetic load data based on time of day.
        The load follows a pattern with peaks in the morning and evening, simulating typical residential energy consumption.
        The load is influenced by a base level (=20).
        """
        ...


class FlexibleLoadComponent(BaseLoadComponent):
    def __init__(self):
        super().__init__(is_critical=False)
