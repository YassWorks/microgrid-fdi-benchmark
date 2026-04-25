from collections.abc import Mapping
from typing import Any

from app.src.attacks.base import BaseAttacker
from app.src.env.evaluation.reward import compute_reward
from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class MicrogridSystem:
    """Represents a microgrid system with components, optional attacker, and penalty configuration."""

    def __init__(
        self,
        components: dict,
        penalties: dict,
        attacker: BaseAttacker | None = None,
    ):
        """
        Initialize the microgrid system.

        Args:
            components: Dictionary of system components (generators, loads, storage, etc.)
            penalties: Dictionary of penalty values for load shedding and curtailment
            attacker: Optional attacker that can modify actions, results, and observations
        """
        self.components = components
        self.attacker = attacker
        self.penalties = penalties
        self.ems = next(
            (comp for comp in self.components.values() if getattr(comp, "type", "") == "ems"),
            None,
        )

    def reset(self, ctx: dict) -> None:
        """Reset all components to their initial state."""
        for comp in self.components.values():
            comp.reset(ctx)

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        """Execute one simulation step with the given action."""
        # 1) Build current observation snapshot and ask EMS for an action.
        observation = self.build_observation_from_system(ctx)
        ems_action = self.ems.decide(observation) if self.ems else {}
        routing, setpoints = self._extract_action_fields(ems_action)

        # 2) If caller provided manual action fields, they override EMS values.
        manual_routing, manual_setpoints = self._extract_action_fields(action)
        if manual_routing:
            routing = manual_routing
        if manual_setpoints:
            setpoints = manual_setpoints

        # 3) First attack surface: attacker can perturb action before execution.
        if self.attacker:
            attacked_action = self.attacker.attack_action(
                ctx, {"routing": routing, "setpoints": setpoints}
            )
            routing, setpoints = self._extract_action_fields(attacked_action)

        # 4) Execute all physical components with the final setpoints.
        results = self._step_components(ctx, setpoints)

        # 5) Second attack surface: attacker can perturb component outputs.
        results = (
            self.attacker.attack_results(results, self.components, ctx)
            if self.attacker
            else results
        )

        # 6) Stabilize outputs into physically consistent energy accounting metrics.
        out = self._stabilize(results, routing)

        # 7) Build post-step observation from current component states.
        obs = self.build_observation_from_system(ctx)

        # 8) Third attack surface: attacker can perturb observation.
        obs = self.attacker.attack_observation(obs) if self.attacker else obs

        # 9) Attach observation and compute reward from stabilized metrics.
        out["observation"] = obs
        out["reward"] = compute_reward(out)

        return out

    def _extract_action_fields(self, action: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        # Accept only mapping-like actions and safely pull routing/setpoints.
        if not isinstance(action, Mapping):
            return {}, {}
        routing = action.get("routing", {})
        setpoints = action.get("setpoints", {})
        routing = dict(routing) if isinstance(routing, Mapping) else {}
        setpoints = dict(setpoints) if isinstance(setpoints, Mapping) else {}
        return routing, setpoints

    def _step_components(self, ctx: dict, setpoints: dict) -> dict[str, dict]:
        """
        Step through each component with the given setpoints.

        Args:
            ctx: Context dictionary
            setpoints: Dictionary of setpoints for each component

        Returns:
            Dictionary of results from each component
        """
        results = {}
        for name, comp in self.components.items():
            # EMS is a controller, not a physical power-producing component.
            if comp.type == "ems":
                continue
            raw_setpoints = setpoints.get(name, {}) if isinstance(setpoints, Mapping) else {}
            comp_setpoints = self._normalize_component_setpoints(comp, raw_setpoints)
            results[name] = comp.step(ctx, comp_setpoints)
        return results

    def _normalize_component_setpoints(self, comp: Any, raw_setpoints: Any) -> dict[str, float]:
        """Normalize sampled/attacked setpoints into the dict schema expected by components."""
        # Already dict-like: pass through.
        if isinstance(raw_setpoints, Mapping):
            return dict(raw_setpoints)

        # Gymnasium samples scalar Box values as ndarray(shape=(1,)).
        if hasattr(raw_setpoints, "item"):
            raw_setpoints = raw_setpoints.item()

        try:
            value = float(raw_setpoints)
        except (TypeError, ValueError):
            value = None

        # Scalar generation action -> expected generation_intensity dict.
        if comp.type == "generation" and value is not None:
            return {"generation_intensity": value}

        # Storage defaults to idle when scalar/invalid input is provided.
        if comp.type == "storage":
            return {"charge_power": 0.0, "discharge_power": 0.0}
        return {}

    def build_observation_from_system(self, ctx: dict) -> dict[str, Any]:
        """
        Build observation dictionary from all system components.

        Args:
            ctx: Context dictionary

        Returns:
            Dictionary containing power and type for each component, plus SOC for storage
        """
        obs = {}
        for name, comp in self.components.items():
            if comp.type == "ems":
                continue
            result = comp.step(ctx, {})
            obs[name] = {"power": result.get("power", 0), "type": comp.type}
            if comp.type == "storage":
                obs[name]["soc"] = comp.soc
                obs[name]["max_charge_kw"] = float(getattr(comp, "max_charge_kw", 0.0))
                obs[name]["max_discharge_kw"] = float(
                    getattr(comp, "max_discharge_kw", 0.0)
                )
                obs[name]["full_soc_threshold"] = float(
                    comp.config.get("full_soc_threshold", 0.999)
                )
                obs[name]["min_discharge_soc"] = float(
                    comp.config.get("min_discharge_soc", 0.2)
                )
        return obs

    def _stabilize(self, results: dict, routing: dict) -> dict[str, Any]:
        """Ensure physical consistency by balancing generation and demand."""
        # 1) Aggregate raw outputs by component role.
        generation = sum(
            max(0.0, float(results.get(name, {}).get("power", 0.0)))
            for name, comp in self.components.items()
            if comp.type == "generation"
        )
        load_demand = sum(
            max(0.0, float(results.get(name, {}).get("power", 0.0)))
            for name, comp in self.components.items()
            if comp.type == "load"
        )

        storage_discharge = sum(
            max(0.0, float(results.get(name, {}).get("discharge_power", 0.0)))
            for name, comp in self.components.items()
            if comp.type == "storage"
        )
        storage_charge = sum(
            max(0.0, float(results.get(name, {}).get("charge_power", 0.0)))
            for name, comp in self.components.items()
            if comp.type == "storage"
        )

        # 2) Build offered/requested energy sides.
        offered = generation + storage_discharge
        requested = load_demand + storage_charge

        # 3) Compute balance terms.
        allocated = min(offered, requested)
        curtailed = max(0.0, offered - requested)
        unmet_load = max(0.0, requested - offered)
        needed_import = unmet_load
        excess_export = curtailed

        # 4) Compute penalties using either short or verbose config keys.
        curtailment_rate = float(
            self.penalties.get("curtailment", self.penalties.get("curtailment_penalty_per_kwh", 0.0))
        )
        load_shedding_rate = float(
            self.penalties.get("load_shedding", self.penalties.get("load_shedding_penalty_per_kwh", 0.0))
        )
        curtailment_penalty = curtailed * curtailment_rate
        load_shedding_penalty = unmet_load * load_shedding_rate

        # 5) Return canonical step summary expected by reward and environment.
        return {
            "generation": generation,
            "load_demand": load_demand,
            "allocated": allocated,
            "curtailed_kwh": curtailed,
            "unmet_load_kwh": unmet_load,
            "needed_import_kwh": needed_import,
            "excess_export_kwh": excess_export,
            "grid_balance_delta": excess_export - needed_import,
            "curtailment_penalty": curtailment_penalty,
            "load_shedding_penalty": load_shedding_penalty,
        }