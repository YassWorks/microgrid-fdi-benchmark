import numpy as np

def generate_load(time:float) -> float:
    """
        Generate synthetic load data based on time of day.
        The load follows a pattern with peaks in the morning and evening, simulating typical residential energy consumption.
        The load is influenced by a base level (=20).

        Next TODO : integrating real load data from an API for more accurate simulations.
    """
    base = 20
    evening_peak = 10 * np.exp(-((time - 19) ** 2) / 10)
    morning_peak = 5 * np.exp(-((time - 8) ** 2) / 10)
    noise = np.random.normal(0, 2)

    return max(5, base + evening_peak + morning_peak + noise)