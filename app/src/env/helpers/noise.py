import numpy as np


def add_noise(value: float, rng: np.random.Generator, std: float = 0.05) -> float:
    """
    Adds Gaussian noise to simulate sensor uncertainty.

    Parameters:
    - value: real measurement
    - std: relative noise level
    """
    noise = rng.normal(0, std * max(abs(value), 1))
    return max(0.0, value + noise)  # ensure non-negative values
