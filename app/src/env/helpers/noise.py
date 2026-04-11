import numpy as np


def add_noise(value: float, std: float = 0.05):
    """
    Adds Gaussian noise to simulate sensor uncertainty.

    Parameters:
    - value: real measurement
    - std: relative noise level
    """
    noise = np.random.normal(0, std * max(abs(value), 1))
    return max(0, value + noise)  # ensure non-negative values
