from typing import Any

from app.src.attacks.base import BaseAttacker
from app.src.env.evaluation.reward import compute_reward


class MicrogridSystem:
    """
    Represents a microgrid system with components, optional attacker, and penalty configuration.

    New contract (step output):
        * reward               (float)
        * grid_financial_delta (float)
        * observation          (dict)
        * generation           (float)  – total renewable actual output
        * load_demand          (float)  – total load demand
        * battery_power        (float)  – net battery power (discharge > 0, charge < 0)
        * grid_power           (float)  – actual grid exchange (import > 0, export < 0)
        * curtailed_kwh        (float)  – excess generation that could not be used
        * import_cost          (float)
        * export_revenue       (float)
        * curtailment_penalty  (float)
        * blackout             (float)  – deficit that caused blackout (> 0 = blackout)
    """

    def __init__(
        self,
        components: dict,
        penalties: dict,
        attacker: BaseAttacker | None = None,
    ):
        self.components = components
        self.attacker = attacker
        self.penalties = penalties

    def reset(self, ctx: dict) -> None:
        for comp in self.components.values():
            if hasattr(comp, "reset"):
                comp.reset(ctx)

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        # TODO: implement actual physics dispatch.
        # For now return a stub so the env can iterate.
        obs = self.get_raw_obs(ctx)
        return {
            "reward": 0.0,
            "grid_financial_delta": 0.0,
            "observation": obs,
            "generation": 0.0,
            "load_demand": 0.0,
            "battery_power": 0.0,
            "grid_power": 0.0,
            "curtailed_kwh": 0.0,
            "import_cost": 0.0,
            "export_revenue": 0.0,
            "curtailment_penalty": 0.0,
            "blackout": 0.0,
        }

    def get_raw_obs(self, ctx: dict) -> dict:
        # obs: dict[str, Any] = {}
        # for name, comp in self.components.items():
        #     obs[name] = {}
        #     if comp.type == "storage":
        #         obs[name]["soc"] = comp.soc
        #         obs[name]["max_charge_kw"] = comp.max_charge_kw
        #         obs[name]["max_discharge_kw"] = comp.max_discharge_kw
        #         obs[name]["full_soc_threshold"] = float(
        #             comp.config["full_soc_threshold"]
        #         )
        #         obs[name]["min_discharge_soc"] = float(comp.config["min_discharge_soc"])
        # return obs
        return {}
