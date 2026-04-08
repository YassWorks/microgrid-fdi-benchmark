import numpy as np


def generate_price(time: float) -> float:
    """
    Generate synthetic electricity price data based on time of day.
    The price follows a pattern with higher prices during peak hours (evening) and lower prices during off-peak hours (night and early morning).
    The price is influenced by a base level (=0.2) and a multiplier during peak hours (=1.5).

    Next TODO : integrating real price data from an API for more accurate simulations.
    """
    peak = time in range(18, 23)
    base_price = 0.2
    peak_multiplier = 1.5
    if peak:
        base_price *= peak_multiplier

    price = base_price + np.random.normal(0, 0.05)
    return max(0.1, price)
