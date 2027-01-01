import numpy as np

from app.src.ems.base import BaseEMS


class SelfConsumptionEMS(BaseEMS):
    """
    Rule without a model or a forecast: charge the batteries with the reported
    surplus of generation over load and discharge them to cover a reported
    deficit. The power is shared in proportion to the battery limits.
    """

    def __init__(self, components: dict):
        self.loads = [n for n, c in components.items() if c.type == "load"]
        self.gens = [n for n, c in components.items() if c.type == "generation"]
        self.batteries = {n: c for n, c in components.items() if c.type == "storage"}
        self.max_charge = sum(c.max_charge_kw for c in self.batteries.values())
        self.max_discharge = sum(c.max_discharge_kw for c in self.batteries.values())

    def decide(self, observation: dict) -> dict:
        load = sum(float(observation[n]["power"][0]) for n in self.loads)
        generation = sum(float(observation[n]["available_power"][0]) for n in self.gens)
        share = float(
            np.clip(
                (load - generation)
                / (self.max_discharge if load > generation else self.max_charge),
                -1.0,
                1.0,
            )
        )
        action = {
            name: {"intensity": np.array([1.0], dtype=np.float32)} for name in self.gens
        }
        for name, battery in self.batteries.items():
            limit = battery.max_discharge_kw if share > 0 else battery.max_charge_kw
            action[name] = {"p_set": np.array([share * limit], dtype=np.float32)}
        return action
