from typing import Any

from app.src.attacks import BaseAttacker
from app.src.env.components.ems.base import BaseEMSComponent
from app.src.env.evaluation.reward import compute_reward
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


DEFAULT_PENALTIES = {
    "curtailment_penalty_per_kwh": 0.1,
    "load_shedding_penalty_per_kwh": 1.0,
}


class MicrogridSystem:
    def __init__(
        self,
        components: dict,
        ems: BaseEMSComponent,
        attacker: BaseAttacker | None = None,
        penalties: dict | None = None,
    ):
        self.components = components
        self.ems = ems
        self.attacker = attacker
        self.penalties = {**DEFAULT_PENALTIES, **(penalties or {})}

    def reset(self, ctx: dict) -> None:
        for comp in self.components.values():
            comp.reset(ctx)

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        obs = self._build_observation(ctx)

        obs = self.attacker.attack_observation(obs) if self.attacker else obs

        routing, setpoints = self.ems.decide(obs)

        results = self._step_components(ctx, setpoints)

        results = (
            self.attacker.attack_results(results, self.components, ctx)
            if self.attacker
            else results
        )

        out = self._stabilize(results, routing)

        out["observation"] = obs
        out["reward"] = compute_reward(out)

        return out

    def _step_components(self, ctx: dict, setpoints: dict) -> dict[str, dict]:
        results = {}
        for name, comp in self.components.items():
            comp_setpoints = setpoints.get(name, {})
            results[name] = comp.step(ctx, comp_setpoints)
        return results

    def _stabilize(self, results: dict, routing: dict) -> dict[str, Any]:
        generation = {
            name: r["power"]
            for name, r in results.items()
            if r["power"] > 0 and name not in ("weather", "price")
        }
        load_demand = {
            name: r["power"]
            for name, r in results.items()
            if name not in generation and name not in ("weather", "price")
        }

        allocated = {sink: 0.0 for sink in load_demand}
        sources = dict(generation)

        for sink, demand in load_demand.items():
            sink_fracs = {
                src: max(0.0, min(1.0, routing.get(src, {}).get(sink, 0.0)))
                for src in sources
            }
            total_frac = sum(sink_fracs.values())
            if total_frac > 0:
                for src in sources:
                    share = sink_fracs[src] / total_frac
                    allocation = min(sources[src] * share, demand - allocated[sink])
                    allocated[sink] += allocation
                    sources[src] -= allocation

        remaining_demand = {
            sink: max(0.0, load_demand[sink] - allocated[sink]) for sink in load_demand
        }
        excess_generation = sum(v for v in sources.values() if v > 0)

        batteries = {n: c for n, c in self.components.items() if c.type == "storage"}
        for bat_name, bat in batteries.items():
            charge_key = f"{bat_name}_charge"
            charge_fracs = {
                src: max(0.0, min(1.0, routing.get(src, {}).get(charge_key, 0.0)))
                for src in sources
            }
            total_frac = sum(charge_fracs.values())
            if total_frac > 0 and excess_generation > 0:
                allocated_to_bat = 0.0
                for src in sources:
                    share = charge_fracs[src] / total_frac
                    allocation = min(sources[src] * share, excess_generation)
                    allocated_to_bat += allocation
                    sources[src] -= allocation
                charge_room = bat.capacity_kwh - bat.soc_kwh
                actual_charge = min(allocated_to_bat, charge_room, bat.max_charge_kw)
                excess_generation -= actual_charge
                allocated[charge_key] = actual_charge
                bat.soc += actual_charge / bat.capacity_kwh
                bat._clamp_soc()

            discharge_key = f"{bat_name}_discharge"
            discharge_fracs = {
                src: max(0.0, min(1.0, routing.get(src, {}).get(discharge_key, 0.0)))
                for src in sources
            }
            total_frac = sum(discharge_fracs.values())
            if total_frac > 0:
                for src in sources:
                    share = discharge_fracs[src] / total_frac
                    allocation = min(sources[src] * share, bat.soc_kwh)
                    sources[src] -= allocation
                    allocated[discharge_key] = (
                        allocated.get(discharge_key, 0.0) + allocation
                    )

        for bat_name, bat in batteries.items():
            discharge_key = f"{bat_name}_discharge"
            if bat.soc > 0:
                discharge = min(
                    remaining_demand.get(bat_name, 0.0),
                    bat.soc_kwh,
                    bat.max_discharge_kw,
                )
                if discharge > 0:
                    remaining_demand[bat_name] = max(
                        0.0, remaining_demand.get(bat_name, 0.0) - discharge
                    )
                    allocated[bat_name] = allocated.get(bat_name, 0.0) + discharge
                    bat.soc -= discharge / bat.capacity_kwh
                    bat._clamp_soc()
                    allocated[discharge_key] = (
                        allocated.get(discharge_key, 0.0) + discharge
                    )

        grid_fracs = {
            src: max(0.0, min(1.0, routing.get(src, {}).get("grid", 0.0)))
            for src in sources
        }
        total_frac = sum(grid_fracs.values())
        if total_frac > 0:
            for src in sources:
                share = grid_fracs[src] / total_frac
                allocation = min(sources[src] * share, bat.max_charge_kw)
                sources[src] -= allocation
                allocated["grid"] = allocated.get("grid", 0.0) + allocation

        curtailed = excess_generation

        loads = {n: c for n, c in self.components.items() if c.type == "load"}
        unmet_load = sum(remaining_demand.get(n, 0.0) for n in loads)
        needed_import = unmet_load

        excess_export = allocated.get("grid", 0.0)

        pricing = results.get("price", {}).get("price", 0.0)
        import_cost = needed_import * pricing
        export_revenue = excess_export * pricing

        load_shedding_penalty = (
            unmet_load * self.penalties["load_shedding_penalty_per_kwh"]
        )
        curtailment_penalty = curtailed * self.penalties["curtailment_penalty_per_kwh"]

        return {
            "generation": generation,
            "load_demand": load_demand,
            "allocated": allocated,
            "curtailed_kwh": curtailed,
            "unmet_load_kwh": unmet_load,
            "needed_import_kwh": needed_import,
            "excess_export_kwh": excess_export,
            "grid_balance_delta": export_revenue - import_cost,
            "curtailment_penalty": curtailment_penalty,
            "load_shedding_penalty": load_shedding_penalty,
        }

    def _build_observation(self, ctx: dict) -> dict[str, Any]:
        obs = {}
        for name, comp in self.components.items():
            result = comp.step(ctx, {})
            obs[name] = {"power": result["power"], "type": comp.type}
            if comp.type == "storage":
                obs[name]["soc"] = comp.soc
        return obs
