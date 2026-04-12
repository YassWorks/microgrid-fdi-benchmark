import numpy as np
from app.src.env.components.generation.base import BaseWindGenerationComponent


class MockWindProduction(BaseWindGenerationComponent):
    def __init__(self):
        super().__init__()

    def wind_generate(
        self,
        wind_speed: float,
        capacity_kw: float,
        rng: np.random.Generator,
    ) -> float:
        """
        Wind production depends on the wind speed and the capacity of the wind turbines.
        Generate synthetic wind production data based on wind speed and turbine capacity.
        The wind production follows a cubic relationship with wind speed, with a cut-off at high speeds to simulate turbine limits.

        Returns: Power output in kW
        """
        _ = rng
        return (capacity_kw * np.clip((wind_speed / 12) ** 3, 0, 1)) if self.on else 0.0


class WindProduction(BaseWindGenerationComponent):
    def __init__(self):
        super().__init__()
