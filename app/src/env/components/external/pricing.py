import numpy as np
from app.src.env.components.external.base import BasePriceDataComponent


class MockPriceData(BasePriceDataComponent):
    def __init__(self):
        super().__init__()

    def generate_price(self, time: float, rng: np.random.Generator) -> float:
        """
        Generate synthetic electricity price data based on time of day.
        The price follows a pattern with higher prices during peak hours (evening) and lower prices during off-peak hours (night and early morning).
        The price is influenced by a base level (=0.2) and a multiplier during peak hours (=1.5).

        In $/kWh.
        """
        peak = time in range(18, 23)
        base_price = 0.2
        peak_multiplier = 1.5
        if peak:
            base_price *= peak_multiplier

        price = base_price + rng.normal(0, 0.05)
        return max(0.1, price)  # In $/kWh


class PriceData(BasePriceDataComponent):
    def __init__(self):
        super().__init__()
