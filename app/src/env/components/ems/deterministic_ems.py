from pprint import pprint

from app.src.env.components.ems.base import BaseEMSComponent


class DeterministicEMS(BaseEMSComponent):
    def decide(self, observation: dict) -> dict:
        # 1) Read the observation and aggregate current system state.
        generation_names = []
        load_names = []
        storage_names = []
        generation_power = 0.0
        load_power = 0.0
        charging_batteries = []
        storage_max_charge: dict[str, float] = {}
        storage_max_discharge: dict[str, float] = {}
        storage_full_soc_threshold: dict[str, float] = {}
        storage_min_discharge_soc: dict[str, float] = {}

        for name, data in observation.items():
            if not isinstance(data, dict):
                continue
            comp_type = data.get("type")
            power = float(data.get("power", 0.0))
            if comp_type == "generation":
                generation_names.append(name)
                generation_power += max(0.0, power)
            elif comp_type == "load":
                load_names.append(name)
                load_power += max(0.0, power)
            elif comp_type == "storage":
                storage_names.append(name)
                soc = float(data.get("soc", 0.0))
                storage_max_charge[name] = float(data.get("max_charge_kw", 0.0))
                storage_max_discharge[name] = float(data.get("max_discharge_kw", 0.0))
                storage_full_soc_threshold[name] = float(
                    data.get("full_soc_threshold", 0.999)
                )
                storage_min_discharge_soc[name] = float(
                    data.get("min_discharge_soc", 0.2)
                )
                if soc < storage_full_soc_threshold[name]:
                    charging_batteries.append(name)

        # 2) Compute how much supply we target:
        # load demand + optional battery charging demand.
        requested_charge_total = sum(storage_max_charge.get(name, 0.0) for name in charging_batteries)
        target_supply = load_power + requested_charge_total
        generation_scale = 0.0 if generation_power <= 0 else min(1.0, target_supply / generation_power)

        # 3) Apply a common generation intensity to all generation units.
        setpoints: dict[str, dict] = {}
        for name in generation_names:
            setpoints[name] = {"generation_intensity": generation_scale}

        # 4) Use any post-load surplus to charge non-full batteries.
        supply_after_generation = generation_power * generation_scale
        surplus_after_load = max(0.0, supply_after_generation - load_power)
        charge_budget = min(surplus_after_load, requested_charge_total)
        for name in storage_names:
            setpoints[name] = {"charge_power": 0.0, "discharge_power": 0.0}
        if charging_batteries and charge_budget > 0:
            remaining = charge_budget
            total_capacity = sum(storage_max_charge.get(name, 0.0) for name in charging_batteries)
            for idx, name in enumerate(charging_batteries):
                cap = storage_max_charge.get(name, 0.0)
                if total_capacity <= 0 or cap <= 0:
                    allocation = 0.0
                elif idx == len(charging_batteries) - 1:
                    allocation = min(cap, remaining)
                else:
                    proportional = charge_budget * (cap / total_capacity)
                    allocation = min(cap, proportional, remaining)
                setpoints[name]["charge_power"] = max(0.0, allocation)
                remaining = max(0.0, remaining - allocation)

        # 5) If generation is short, use eligible batteries to cover deficit.
        demand_after_generation = max(0.0, load_power - supply_after_generation)
        discharging_batteries = [
            n
            for n in storage_names
            if float(observation.get(n, {}).get("soc", 0.0))
            > storage_min_discharge_soc.get(n, 0.2)
            and storage_max_discharge.get(n, 0.0) > 0.0
        ]
        if demand_after_generation > 0 and discharging_batteries:
            discharge_budget = min(
                demand_after_generation,
                sum(storage_max_discharge.get(name, 0.0) for name in discharging_batteries),
            )
            remaining = discharge_budget
            total_capacity = sum(
                storage_max_discharge.get(name, 0.0) for name in discharging_batteries
            )
            for idx, name in enumerate(discharging_batteries):
                cap = storage_max_discharge.get(name, 0.0)
                if total_capacity <= 0 or cap <= 0:
                    allocation = 0.0
                elif idx == len(discharging_batteries) - 1:
                    allocation = min(cap, remaining)
                else:
                    proportional = discharge_budget * (cap / total_capacity)
                    allocation = min(cap, proportional, remaining)
                setpoints[name]["discharge_power"] = max(0.0, allocation)
                remaining = max(0.0, remaining - allocation)

        # 6) Build a complete routing payload matching environment action schema.
        # Current stabilizer computes energy physics from component outputs, but this
        # routing structure keeps the action contract complete and future-proof.
        sources = generation_names + ["grid"]
        sinks = (
            load_names
            + [f"{name}_charge" for name in storage_names]
            + [f"{name}_discharge" for name in storage_names]
            + ["grid"]
        )
        routing = {
            source: {sink: 0.0 for sink in sinks}
            for source in sources
        }

        if load_names:
            load_share = 1.0 / len(load_names)
            for source in generation_names:
                for load_name in load_names:
                    routing[source][load_name] = load_share

        for battery_name in charging_batteries:
            battery_sink = f"{battery_name}_charge"
            if battery_sink in routing["grid"]:
                routing["grid"][battery_sink] = 1.0 / max(1, len(charging_batteries))

        # 7) Return policy action consumed by the microgrid system step.
        return {"routing": routing, "setpoints": setpoints}
