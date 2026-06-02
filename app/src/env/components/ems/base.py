from abc import ABC, abstractmethod


class BaseEMS(ABC):

    def reset(self) -> None:
        return None

    @abstractmethod
    def decide(self, observation: dict) -> dict: ...
