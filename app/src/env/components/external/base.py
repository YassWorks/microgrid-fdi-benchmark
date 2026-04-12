from abc import ABC, abstractmethod

import numpy as np

from app.src.env.components.base import BaseComponent


class BaseExternalDataComponent(BaseComponent, ABC):
    def __init__(self):
        super().__init__()


class BasePriceDataComponent(BaseExternalDataComponent):
    @abstractmethod
    def generate_price(self, time: float, rng: np.random.Generator) -> float:
        raise NotImplementedError


class BaseWeatherDataComponent(BaseExternalDataComponent):
    @abstractmethod
    def generate_weather(
        self, time: float, rng: np.random.Generator
    ) -> tuple[float, float, float]:
        raise NotImplementedError
