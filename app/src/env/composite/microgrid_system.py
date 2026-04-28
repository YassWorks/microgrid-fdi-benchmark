from collections.abc import Mapping
from typing import Any

from app.src.attacks.base import BaseAttacker
from app.src.env.evaluation.reward import compute_reward
from app.src.utils.logger import get_logger
from app.src.utils.monitoring import Monitoring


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
            (
                comp
                for comp in self.components.values()
                if getattr(comp, "type", "") == "ems"
            ),
            None,
        )
        self._last_observation: dict[str, Any] | None = None

    def reset(self, ctx: dict) -> None:
        """Reset all components to their initial state."""
        for comp in self.components.values():
            comp.reset(ctx)
        self._last_observation = None

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        """
        Execute one simulation step with the given action.
        We keep the latest observation snapshot so EMS decisions are based on
        a coherent previous state (not on freshly re-sampled stochastic values).
        """
        if self._last_observation is None:
            self._last_observation = self.build_observation_from_system(ctx)
        observation = self._last_observation
        routing, setpoints = self._resolve_action(ctx, action, observation)

        # Single-pass simulation for consistency:
        # external data -> context injection -> physical component stepping.
        step_ctx, external_results, results = self._simulate_once(ctx, setpoints)
        results = (
            self.attacker.attack_results(results, self.components, step_ctx)
            if self.attacker
            else results
        )
        if self.attacker:
            Monitoring.record_attack("results")

        # Stabilize turns raw outputs into accounting metrics used by env/reward.
        price = self._extract_price(external_results)
        Monitoring.record_price(price)
        out = self._stabilize(results, routing, price)
        obs = self._build_observation_from_outputs(results, external_results)
        self._last_observation = obs

        obs = self.attacker.attack_observation(obs) if self.attacker else obs
        if self.attacker:
            Monitoring.record_attack("observation")

        out["observation"] = obs
        out["reward"] = compute_reward(out)

        return out

    def _resolve_action(
        self, ctx: dict, action: dict, observation: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Merge order:
        1) EMS default action
        2) caller-provided manual overrides
        3) attacker perturbation (if present)
        """
        ems_action = self.ems.decide(observation) if self.ems else {}
        routing, setpoints = self._extract_action_fields(ems_action)

        manual_routing, manual_setpoints = self._extract_action_fields(action)
        if manual_routing:
            routing = manual_routing
        if manual_setpoints:
            setpoints = manual_setpoints

        if self.attacker:
            attacked_action = self.attacker.attack_action(
                ctx, {"routing": routing, "setpoints": setpoints}
            )
            Monitoring.record_attack("action")
            routing, setpoints = self._extract_action_fields(attacked_action)
        return routing, setpoints

    def _simulate_once(
        self, ctx: dict, setpoints: dict
    ) -> tuple[dict[str, Any], dict[str, dict], dict[str, dict]]:
        """
        Keep one deterministic pass per timestep to avoid double-stepping
        components when generating observations.
        """
        step_ctx = dict(ctx)
        external_results = self._step_external_components(step_ctx)
        self._inject_external_context(step_ctx, external_results)
        results = self._step_components(step_ctx, setpoints)
        return step_ctx, external_results, results

    def _extract_action_fields(
        self, action: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(action, Mapping):
            return {}, {}
        routing = action.get("routing", {})
        setpoints = action.get("setpoints", {})
        routing = dict(routing) if isinstance(routing, Mapping) else {}
        setpoints = dict(setpoints) if isinstance(setpoints, Mapping) else {}
        return routing, setpoints

    def _step_components(self, ctx: dict, setpoints: dict) -> dict[str, dict]:
        results = {}
        for name, comp in self.components.items():
            # EMS/external are controllers/data providers, not dispatched assets.
            if comp.type in {"ems", "external"}:
                continue
            raw_setpoints = (
                setpoints.get(name, {}) if isinstance(setpoints, Mapping) else {}
            )
            comp_setpoints = self._normalize_component_setpoints(comp, raw_setpoints)
            results[name] = comp.step(ctx, comp_setpoints)
        return results

    def _step_external_components(self, ctx: dict) -> dict[str, dict]:
        external_results: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type != "external":
                continue
            result = comp.step(ctx, {})
            external_results[name] = result if isinstance(result, Mapping) else {}
        return external_results

    def _inject_external_context(
        self, ctx: dict, external_results: dict[str, dict]
    ) -> None:
        """
        Components consume weather/price via ctx. We consolidate external
        component outputs here so generation/load logic can read them naturally.
        """
        weather_ctx: dict[str, Any] = {}
        price_ctx: dict[str, Any] = {}
        for data in external_results.values():
            if not isinstance(data, Mapping):
                continue
            if any(k in data for k in ("temperature", "cloud_cover", "wind_speed")):
                weather_ctx.update(data)
            if "price" in data:
                price_ctx.update(data)
        if weather_ctx:
            ctx["weather"] = weather_ctx
        if price_ctx:
            ctx["price"] = price_ctx

    def _normalize_component_setpoints(
        self, comp: Any, raw_setpoints: Any
    ) -> dict[str, float]:
        """
        Accept both dict-style setpoints and scalar Box samples.
        This keeps action parsing robust for manual actions and random samples.
        """
        if isinstance(raw_setpoints, Mapping):
            return dict(raw_setpoints)

        if hasattr(raw_setpoints, "item"):
            raw_setpoints = raw_setpoints.item()

        try:
            value = float(raw_setpoints)
        except (TypeError, ValueError):
            value = None

        if comp.type == "generation" and value is not None:
            return {"generation_intensity": value}
        if comp.type == "storage":
            return {"charge_power": 0.0, "discharge_power": 0.0}
        return {}

    def build_observation_from_system(self, ctx: dict) -> dict[str, Any]:
        _, external_results, results = self._simulate_once(ctx, {})
        obs = self._build_observation_from_outputs(results, external_results)
        self._last_observation = obs
        return obs

    def _build_observation_from_outputs(
        self, results: dict[str, dict], external_results: dict[str, dict]
    ) -> dict[str, Any]:
        """
        Observation is built from the same outputs computed in this timestep.
        No component.step() call here -> no accidental stochastic drift.
        """
        obs: dict[str, Any] = {}
        for name, comp in self.components.items():
            if comp.type == "ems":
                continue
            if comp.type == "external":
                data = external_results.get(name, {})
                obs[name] = {
                    "power": 0.0,
                    "type": comp.type,
                    **(dict(data) if isinstance(data, Mapping) else {}),
                }
                continue

            result = results.get(name, {})
            obs[name] = {
                "power": (
                    float(result.get("power", 0.0))
                    if isinstance(result, Mapping)
                    else 0.0
                ),
                "type": comp.type,
            }
            if comp.type == "storage":
                obs[name].update(self._storage_observation_fields(comp))
        return obs

    def _storage_observation_fields(self, comp: Any) -> dict[str, float]:
        """
        Surface battery capabilities/limits to EMS via observation so EMS
        stays policy-focused and storage-specific constraints stay on storage.
        """
        return {
            "soc": comp.soc,
            "max_charge_kw": float(getattr(comp, "max_charge_kw", 0.0)),
            "max_discharge_kw": float(getattr(comp, "max_discharge_kw", 0.0)),
            "full_soc_threshold": float(comp.config.get("full_soc_threshold", 0.999)),
            "min_discharge_soc": float(comp.config.get("min_discharge_soc", 0.2)),
        }

    def _sum_by_type(
        self, results: dict, comp_type: str, field: str = "power"
    ) -> float:
        """
        Small helper used by stabilizer to reduce repeated aggregation code.
        """
        total = 0.0
        for name, comp in self.components.items():
            if comp.type != comp_type:
                continue
            total += max(0.0, self._to_float(results.get(name, {}).get(field, 0.0)))
        return total

    def _stabilize(
        self, results: dict, routing: dict, price: float = 0.0
    ) -> dict[str, Any]:
        """
        Ensure physical consistency by balancing generation and demand.
        Tracks financial flows using the provided energy price ($/kWh).
        """
        generation = self._sum_by_type(results, "generation")
        load_demand = self._sum_by_type(results, "load")
        storage_discharge = self._sum_by_type(results, "storage", "discharge_power")
        storage_charge = self._sum_by_type(results, "storage", "charge_power")

        offered = generation + storage_discharge
        requested = load_demand + storage_charge

        allocated = min(offered, requested)
        curtailed = max(0.0, offered - requested)
        unmet_load = max(0.0, requested - offered)
        needed_import = unmet_load
        excess_export = curtailed

        import_cost = needed_import * price
        export_revenue = excess_export * price

        curtailment_rate = float(
            self.penalties.get(
                "curtailment", self.penalties.get("curtailment_penalty_per_kwh", 0.0)
            )
        )
        load_shedding_rate = float(
            self.penalties.get(
                "load_shedding",
                self.penalties.get("load_shedding_penalty_per_kwh", 0.0),
            )
        )
        curtailment_penalty = curtailed * curtailment_rate
        load_shedding_penalty = unmet_load * load_shedding_rate

        return {
            "generation": generation,
            "load_demand": load_demand,
            "allocated": allocated,
            "curtailed_kwh": curtailed,
            "unmet_load_kwh": unmet_load,
            "needed_import_kwh": needed_import,
            "excess_export_kwh": excess_export,
            "import_cost": import_cost,
            "export_revenue": export_revenue,
            "grid_financial_delta": export_revenue - import_cost,
            "curtailment_penalty": curtailment_penalty,
            "load_shedding_penalty": load_shedding_penalty,
        }

    def _extract_price(self, external_results: dict[str, dict]) -> float:
        for data in external_results.values():
            if isinstance(data, Mapping) and "price" in data:
                return float(data["price"])
        return 0.0

    def _to_float(self, value: Any) -> float:
        """Normalizes numpy scalars / native numbers into float safely."""
        if hasattr(value, "item"):
            value = value.item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
