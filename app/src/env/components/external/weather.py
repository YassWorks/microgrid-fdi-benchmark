import numpy as np
from app.src.env.components.external.base import BaseWeatherDataComponent


class MockWeatherData(BaseWeatherDataComponent):
    def __init__(self):
        super().__init__()

    def generate_weather(
        self, time: float, rng: np.random.Generator
    ) -> tuple[float, float, float]:
        """
        Generate synthetic weather data based on time of day.
        The temperature follows a sinusoidal pattern with added noise, while cloud cover
        and wind speed are generated using random distributions to simulate variability.

        Returns :
            - temperature (°C): A value that fluctuates between 10 and 30 degrees, peaking around midday.
            - cloud_cover (0-1): A value representing cloud cover, where 0 is clear and 1 is fully cloudy.
            - wind_speed (m/s): A value representing wind speed, with a maximum of 20 m/s.
        """
        temperature = 20 + 10 * np.sin(2 * np.pi * time / 24) + rng.normal(0, 1)
        cloud = np.clip(rng.beta(2, 5), 0, 1)
        wind = np.clip(rng.normal(8, 2), 0, 20)
        return temperature, cloud, wind


class WeatherData(BaseWeatherDataComponent):
    def __init__(self):
        super().__init__()
