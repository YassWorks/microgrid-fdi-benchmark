from abc import ABC, abstractmethod

_ALL_SURFACES = frozenset({"action", "observation", "results"})


class BaseAttacker(ABC):
    observation_attack_scope = "system"

    def __init__(self, enabled_surfaces: list[str] | None = None):
        self._enabled: set[str] = (
            _ALL_SURFACES if enabled_surfaces is None else set(enabled_surfaces)
        )

    def reset(self, ctx: dict | None = None) -> None:
        return None

    @abstractmethod
    def attack_action(self, ctx: dict, action: dict) -> dict:
        return action

    @abstractmethod
    def attack_results(self, results: dict, components: dict, ctx: dict) -> dict:
        return results

    @abstractmethod
    def attack_observation(self, obs: dict) -> dict:
        return obs
