import numpy as np
from app.src.env.components.generation.base import BaseGenerationComponent


class MockWindProduction(BaseGenerationComponent):
    def wind_production(wind_speed: float, capacity: float) -> float:
        """
        Wind production depends on the wind speed and the capacity of the wind turbines.
        Generate synthetic wind production data based on wind speed and turbine capacity.
        The wind production follows a cubic relationship with wind speed, with a cut-off at high speeds to simulate turbine limits.
        """
        return capacity * np.clip(wind_speed / 12**3, 0, 1)


class WindProduction(BaseGenerationComponent): ...
