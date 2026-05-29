from abc import ABC, abstractmethod


class BaseAttacker(ABC):

    @abstractmethod
    def attack_action(self, ctx: dict, action: dict) -> dict:
        return action

    @abstractmethod
    def attack_results(self, results: dict, components: dict, ctx: dict) -> dict:
        return results

    @abstractmethod
    def attack_observation(self, obs: dict) -> dict:
        return obs
