import numpy as np
from app.src.env.components.generation.base import BaseSolarGenerationComponent


class MockSolarProduction(BaseSolarGenerationComponent):
    def __init__(self):
        super().__init__()

    def solar_generate(
        self,
        time: float,
        cloud: float,
        capacity_kw: float,
        rng: np.random.Generator,
    ) -> float:
        """
        Solar production depends on the time of day, cloud cover, and the capacity of the solar panels.
        Generate synthetic solar production data based on time of day, cloud cover, and solar panel capacity.
        The solar production follows a sinusoidal pattern peaking around midday, with cloud cover reducing the production.

        Returns: Power output in kW
        """
        _ = rng
        daylight = max(0, np.sin((time - 6) / 12 * np.pi))
        return (capacity_kw * daylight * (1 - cloud)) if self.on else 0.0


class SolarProduction(BaseSolarGenerationComponent):
    def __init__(self):
        super().__init__()
