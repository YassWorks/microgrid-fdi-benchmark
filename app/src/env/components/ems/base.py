from abc import ABC, abstractmethod


class BaseEMS(ABC):

    @abstractmethod
    def decide(self, observation: dict) -> dict: ...
