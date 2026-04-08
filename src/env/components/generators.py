import numpy as np


def solar_production(time: float, cloud: float, capacity: float) -> float:
    """
    Solar production depends on the time of day, cloud cover, and the capacity of the solar panels.
    Generate synthetic solar production data based on time of day, cloud cover, and solar panel capacity.
    The solar production follows a sinusoidal pattern peaking around midday, with cloud cover reducing the production.
    """
    daylight = max(0, np.sin((time - 6) / 12 * np.pi))
    return capacity * daylight * (1 - cloud)


def wind_production(wind_speed: float, capacity: float) -> float:
    """
    Wind production depends on the wind speed and the capacity of the wind turbines.
    Generate synthetic wind production data based on wind speed and turbine capacity.
    The wind production follows a cubic relationship with wind speed, with a cut-off at high speeds to simulate turbine limits.
    """
    return capacity * np.clip(wind_speed / 12**3, 0, 1)


def chp_output(action: float, capacity: float) -> float:
    """
    CHP : Combined Heat and Power production depends on the control action and the capacity of the CHP unit.
        Generate synthetic CHP output based on the control action and CHP capacity.
        The output is directly proportional to the control action, which represents the level of operation of the CHP unit.
    CHP is controllable thermal generator.
    """
    return action * capacity
