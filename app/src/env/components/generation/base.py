from abc import ABC, abstractmethod

import numpy as np

from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent, ABC):
    def __init__(self):
        super().__init__()
        self.on: bool = True

    def toggle(self):
        self.on = not self.on

    def enable(self):
        self.on = True

    def disable(self):
        self.on = False


class BaseSolarGenerationComponent(BaseGenerationComponent):
    @abstractmethod
    def solar_generate(
        self,
        time: float,
        cloud: float,
        capacity_kw: float,
        rng: np.random.Generator,
    ) -> float:
        raise NotImplementedError


class BaseWindGenerationComponent(BaseGenerationComponent):
    @abstractmethod
    def wind_generate(
        self,
        wind_speed: float,
        capacity_kw: float,
        rng: np.random.Generator,
    ) -> float:
        raise NotImplementedError


class BaseCHPGenerationComponent(BaseGenerationComponent):
    @abstractmethod
    def chp_generate(
        self,
        action: float,
        capacity_kw: float,
        rng: np.random.Generator,
    ) -> float:
        raise NotImplementedError
