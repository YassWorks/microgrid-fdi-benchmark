from abc import ABC, abstractmethod


class BaseEMS(ABC):
    """Energy management system: maps one observation to one action dict."""

    def reset(self) -> None:
        return None

    @abstractmethod
    def decide(self, observation: dict) -> dict: ...
