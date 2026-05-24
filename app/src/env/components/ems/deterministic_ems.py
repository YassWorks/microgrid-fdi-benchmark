from app.src.env.components.ems.base import BaseEMS


class DeterministicEMS(BaseEMS):
    """Rule-based EMS that computes routing and component setpoints."""

    def __init__(self, component_types: dict[str, str] | None = None):
        self.component_types = component_types or {}

    def decide(self, observation: dict) -> dict:
        """Return EMS decisions from the current environment observation."""
        state = self._parse_observation(observation)
        setpoints = self._compute_setpoints(state)
        routing = self._build_routing(state)
        return {"routing": routing, "setpoints": setpoints}

    def _parse_observation(self, observation: dict) -> dict:
        """Extract aggregated generation/load/storage state from observation."""
        generation_names = []
        generation_power = 0.0
        load_names = []
        load_power = 0.0
        storage_names = []
        storage_info = {}

        for name, data in observation.items():
            if not isinstance(data, dict):
                continue
            comp_type = self.component_types.get(name)
            power = float(data.get("power", 0.0))

            if comp_type == "generation":
                generation_names.append(name)
                generation_power += max(0.0, power)
            elif comp_type == "load":
                load_names.append(name)
                load_power += max(0.0, power)
            elif comp_type == "storage":
                storage_names.append(name)
                storage_info[name] = {
                    "soc": float(data.get("soc", 0.0)),
                    "max_charge_kw": float(data.get("max_charge_kw", 0.0)),
                    "max_discharge_kw": float(data.get("max_discharge_kw", 0.0)),
                    "full_soc_threshold": float(data.get("full_soc_threshold", 0.999)),
                    "min_discharge_soc": float(data.get("min_discharge_soc", 0.2)),
                }

        return {
            "generation_names": generation_names,
            "generation_power": generation_power,
            "load_names": load_names,
            "load_power": load_power,
            "storage_names": storage_names,
            "storage_info": storage_info,
        }

    def _compute_setpoints(self, state: dict) -> dict[str, dict]:
        """Build generation and storage setpoints from parsed state."""
        setpoints = {}
        gen_scale = self._compute_generation_scale(state)
        for name in state["generation_names"]:
            setpoints[name] = {"generation_intensity": gen_scale}

        for name in state["storage_names"]:
            setpoints[name] = {"charge_power": 0.0, "discharge_power": 0.0}

        supply_after_load = max(
            0.0, state["generation_power"] * gen_scale - state["load_power"]
        )
        self._allocate_surplus_charging(state, setpoints, supply_after_load)
        self._allocate_deficit_discharging(state, setpoints, supply_after_load)
        return setpoints

    def _compute_generation_scale(self, state: dict) -> float:
        """Compute a generation intensity that covers load and useful charging."""
        generation_power = state["generation_power"]
        load_power = state["load_power"]
        charging_demand = sum(
            info["max_charge_kw"]
            for info in state["storage_info"].values()
            if info["soc"] < info["full_soc_threshold"]
        )
        target_supply = load_power + charging_demand
        if generation_power <= 0:
            return 0.0
        return min(1.0, target_supply / generation_power)

    def _allocate_surplus_charging(
        self, state: dict, setpoints: dict, surplus: float
    ) -> None:
        """Distribute available surplus power across chargeable batteries."""
        charging_batteries = [
            name
            for name, info in state["storage_info"].items()
            if info["soc"] < info["full_soc_threshold"] and info["max_charge_kw"] > 0
        ]
        if not charging_batteries or surplus <= 0:
            return

        total_capacity = sum(
            state["storage_info"][n]["max_charge_kw"] for n in charging_batteries
        )
        charge_budget = min(surplus, total_capacity)

        remaining = charge_budget
        for idx, name in enumerate(charging_batteries):
            cap = state["storage_info"][name]["max_charge_kw"]
            if total_capacity <= 0 or cap <= 0:
                allocation = 0.0
            elif idx == len(charging_batteries) - 1:
                allocation = min(cap, remaining)
            else:
                proportional = charge_budget * (cap / total_capacity)
                allocation = min(cap, proportional, remaining)
            setpoints[name]["charge_power"] = max(0.0, allocation)
            remaining = max(0.0, remaining - allocation)

    def _allocate_deficit_discharging(
        self, state: dict, setpoints: dict, surplus: float
    ) -> None:
        """Distribute discharge demand across eligible batteries."""
        if surplus >= 0:
            return

        deficit = abs(surplus)
        discharging_batteries = [
            name
            for name, info in state["storage_info"].items()
            if info["soc"] > info["min_discharge_soc"] and info["max_discharge_kw"] > 0
        ]
        if not discharging_batteries:
            return

        total_capacity = sum(
            state["storage_info"][n]["max_discharge_kw"] for n in discharging_batteries
        )
        discharge_budget = min(deficit, total_capacity)

        remaining = discharge_budget
        for idx, name in enumerate(discharging_batteries):
            cap = state["storage_info"][name]["max_discharge_kw"]
            if total_capacity <= 0 or cap <= 0:
                allocation = 0.0
            elif idx == len(discharging_batteries) - 1:
                allocation = min(cap, remaining)
            else:
                proportional = discharge_budget * (cap / total_capacity)
                allocation = min(cap, proportional, remaining)
            setpoints[name]["discharge_power"] = max(0.0, allocation)
            remaining = max(0.0, remaining - allocation)

    def _build_routing(self, state: dict) -> dict:
        """Create routing weights between energy sources and sinks."""
        generation_names = state["generation_names"]
        load_names = state["load_names"]
        storage_names = state["storage_names"]

        battery_charge_sinks = [f"{n}_charge" for n in storage_names]
        battery_discharge_sources = [f"{n}_discharge" for n in storage_names]
        energy_sources = generation_names + battery_discharge_sources + ["grid_import"]
        energy_sinks = load_names + battery_charge_sinks + ["grid_export"]

        routing = {src: {sink: 0.0 for sink in energy_sinks} for src in energy_sources}

        if load_names:
            load_share = 1.0 / len(load_names)
            for src in generation_names:
                for sink in load_names:
                    routing[src][sink] = load_share

        charging_batteries = [
            name
            for name, info in state["storage_info"].items()
            if info["soc"] < info["full_soc_threshold"]
        ]
        for battery_name in charging_batteries:
            battery_sink = f"{battery_name}_charge"
            if battery_sink in routing.get("grid_import", {}):
                routing["grid_import"][battery_sink] = 1.0 / max(
                    1, len(charging_batteries)
                )

        return routing
