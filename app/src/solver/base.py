from abc import ABC, abstractmethod


class BaseSolver(ABC):
    """Abstract base for microgrid dispatch solvers."""

    @abstractmethod
    def solve(self, observation: dict, component_types: dict[str, str]) -> dict:
        """
        Solve for the optimal action dict given the current observation.

        Returns a dict with keys:
            - action: dict  (the structured action for env.step)
            - fallback: bool
            - reason: str | None
        """
        pass
