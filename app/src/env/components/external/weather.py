import numpy as np
from app.src.env.components.external.base import BaseExternalDataComponent


class MockWeatherData(BaseExternalDataComponent):
    def __init__(self):
        super().__init__()

    def generate_weather(self, time: float):
        """
        Generate synthetic weather data based on time of day.
        The temperature follows a sinusoidal pattern with added noise, while cloud cover
        and wind speed are generated using random distributions to simulate variability.

        Returns :
            - temperature (°C): A value that fluctuates between 10 and 30 degrees, peaking around midday.
            - cloud_cover (0-1): A value representing cloud cover, where 0 is clear and 1 is fully cloudy.
            - wind_speed (m/s): A value representing wind speed, with a maximum of 20 m/s.
        """
        temperature = 20 + 10 * np.sin(2 * np.pi * time / 24) + np.random.normal(0, 1)
        cloud = np.clip(np.random.beta(2, 5), 0, 1)
        wind = np.clip(np.random.normal(8, 2), 0, 20)
        return temperature, cloud, wind


class WeatherData(BaseExternalDataComponent):
    def __init__(self):
        super().__init__()
