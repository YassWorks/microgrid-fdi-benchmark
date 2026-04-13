from abc import ABC, abstractmethod

import numpy as np

from app.src.env.components.base import BaseComponent


class BaseLoadComponent(BaseComponent, ABC):
    def __init__(self, is_critical: bool = False):
        super().__init__()
        self.is_critical = is_critical

    @abstractmethod
    def load_consume(self, time: float, rng: np.random.Generator) -> float:
        raise NotImplementedError
