from collections.abc import Mapping
from typing import Any

import numpy as np

from app.src.attacks.base import BaseAttacker
from app.src.env.evaluation.reward import compute_dense_penalties, compute_reward
from app.src.utils.logger import get_logger

logger = get_logger(__name__)


class MicrogridSystem:
    """
    Represents a microgrid system with components, optional attacker, and penalty configuration.

    Power balance (single-bus model):
        P_generation + P_battery + P_grid = P_load

    Sign convention:
        * Generation  : positive  (source)
        * Battery > 0 : discharge (source)
        * Battery < 0 : charge    (sink)
        * Grid    > 0 : import    (source)
        * Grid    < 0 : export    (sink)
        * Load    > 0 : demand    (sink)

    The EMS controls generation intensity (solar and wind), battery p_set,
    and grid p_set. The simulator steps all components, then resolves any
    imbalance by adjusting the actual grid flow within limits. If grid
    limits are insufficient, a remaining deficit becomes blackout, and a
    remaining surplus is curtailed up to the generation output; surplus
    beyond that is not resolved.
    """

    def __init__(
        self,
        components: dict,
        penalties: dict,
        max_import_kw: float = 100.0,
        max_export_kw: float = 100.0,
        attacker: BaseAttacker | None = None,
    ):
        self.components = components
        self.attacker = attacker
        self.penalties = penalties
        self.max_import_kw = float(max_import_kw)
        self.max_export_kw = float(max_export_kw)

    def reset(self, ctx: dict) -> None:
        for comp in self.components.values():
            comp.reset(ctx)
        if self.attacker is not None:
            self.attacker.reset(ctx)

    def step(
        self, ctx: dict, action: dict, previous_action: dict | None = None
    ) -> dict[str, Any]:
        """
        Steps the microgrid system with the given context and EMS action, returning
        the results including power flows, costs, penalties, and observation.

        This also applies any attacks to the action, component results,
        and observation as defined by the attacker.

        Steps:
            1. Step external data sources (weather, price)
            2. Step physical components with EMS setpoints
            3. Extract aggregate power flows
            4. Get EMS grid intent
            5. Resolve power balance
               -> must satisfy: p_gen + p_battery + p_grid_actual = p_load
               -> clamp to physical grid limits
            6. Compute residual imbalance after grid clamping
            7. Apply curtailment or blackout
            8. Extract price
            9. Financial accounting
            10. Penalties
            11. Build observation
        """

        action = self._apply_action_attack(ctx, action)

        step_ctx = dict(ctx)
        external_results = self._step_external_components(step_ctx)
        self._inject_external_context(step_ctx, external_results)

        physical_results = self._step_physical_components(step_ctx, action)
        physical_results = self._apply_results_attack(physical_results, step_ctx)

        p_gen = self._sum_by_type(physical_results, "generation", "power")
        p_load = self._sum_by_type(physical_results, "load", "power")
        p_battery = self._sum_by_type(physical_results, "storage", "power")
        available_generation_power = self._sum_by_type(
            physical_results, "generation", "available_power"
        )
        time_of_day = int(self._to_float(step_ctx.get("time", 0.0))) % 24

        grid_action = action["grid"]
        p_grid_set = self._to_float(grid_action["p_set"])
        p_grid_set = max(-self.max_export_kw, min(self.max_import_kw, p_grid_set))

        # compute imbalance assuming the EMS's chosen grid flow.
        # imbalance > 0 -> deficit (need more supply)
        # imbalance < 0 -> surplus (need less supply)
        imbalance = p_load - p_gen - p_battery - p_grid_set

        curtailed = 0.0
        blackout = 0.0
        p_grid_actual = p_grid_set

        if imbalance > 0:  # deficit
            import_headroom = self.max_import_kw - p_grid_set
            extra_import = min(imbalance, import_headroom)
            p_grid_actual = p_grid_set + extra_import
            blackout = imbalance - extra_import

        elif imbalance < 0:  # surplus
            export_headroom = self.max_export_kw + p_grid_set
            extra_export = min(-imbalance, export_headroom)
            p_grid_actual = p_grid_set - extra_export
            remaining_surplus = -imbalance - extra_export
            if remaining_surplus > 0:
                # only generation can be curtailed; the rest is battery surplus
                curtailed = min(remaining_surplus, max(p_gen, 0.0))
                p_gen -= curtailed
                p_grid_required = (
                    p_load - p_gen - p_battery
                )  # Recompute grid with reduced generation
                p_grid_actual = max(
                    -self.max_export_kw, min(self.max_import_kw, p_grid_required)
                )

        price = self._extract_price(external_results)

        import_kwh = max(0.0, p_grid_actual)
        export_kwh = max(0.0, -p_grid_actual)
        import_cost = import_kwh * price
        export_revenue = export_kwh * price
        grid_financial_delta = export_revenue - import_cost

        curtailment_rate = self.penalties["curtailment_penalty_per_kwh"]
        curtailment_price_reference = self.penalties["curtailment_price_reference"]
        curtailment_price_sensitivity = self.penalties["curtailment_price_sensitivity"]
        curtailment_price_multiplier = 1.0
        if curtailment_price_reference > 0:
            curtailment_price_multiplier += curtailment_price_sensitivity * max(
                0.0, (price / curtailment_price_reference) - 1.0
            )
        # incentive to not waste green energy
        curtailment_penalty = (
            curtailed * curtailment_rate * curtailment_price_multiplier
        )

        battery_degradation_rate = self.penalties["battery_degradation_penalty_per_kwh"]
        battery_degradation_penalty = abs(p_battery) * battery_degradation_rate

        # incentivise self-consumption / islanding
        grid_exchange_rate = self.penalties["grid_exchange_penalty_per_kwh"]
        grid_exchange_penalty = abs(p_grid_actual) * grid_exchange_rate

        # per-component actual outputs for debugging / monitoring
        component_results: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type == "external":
                continue
            result = physical_results[name]
            result_copy = dict(result)
            if comp.type == "storage":
                result_copy["min_discharge_soc"] = float(comp.min_discharge_soc)
                result_copy["full_soc_threshold"] = float(comp.full_soc_threshold)
                result_copy["capacity_kwh"] = float(comp.capacity_kwh)
            component_results[name] = result_copy

        current_balance = self._to_float(step_ctx.get("balance", 0.0))
        initial_balance = self._to_float(
            step_ctx.get("initial_balance", self.penalties.get("initial_balance", 0.0))
        )
        projected_balance = current_balance + grid_financial_delta

        balance_reserve_floor_ratio = float(
            self.penalties.get("balance_reserve_floor_ratio", 0.0)
        )
        balance_reserve_penalty_rate = float(
            self.penalties.get("balance_reserve_penalty_per_unit", 0.0)
        )

        soc_centering_penalty_rate = float(
            self.penalties.get("soc_centering_penalty_per_unit", 0.0)
        )
        battery_reserve_penalty_rate = float(
            self.penalties.get("battery_reserve_penalty_per_kwh", 0.0)
        )
        battery_reserve_floor_ratio = float(
            self.penalties.get("battery_reserve_floor_ratio", 0.0)
        )
        battery_reserve_gap_sensitivity = float(
            self.penalties.get("battery_reserve_gap_sensitivity", 0.0)
        )
        battery_reserve_night_boost = float(
            self.penalties.get("battery_reserve_night_boost", 0.0)
        )

        blackout_penalty_rate = float(self.penalties["blackout_penalty_per_kwh"])
        blackout_penalty = blackout * blackout_penalty_rate

        action_variation_penalty = self._action_variation_penalty(
            action, previous_action
        )

        obs = self._build_observation(physical_results, external_results)
        obs = self._apply_observation_attack(obs)

        out = {
            "generation": p_gen,
            "load_demand": p_load,
            "available_generation_power": available_generation_power,
            "battery_power": p_battery,
            "grid_power": p_grid_actual,
            "curtailed_kwh": curtailed,
            "import_cost": import_cost,
            "export_revenue": export_revenue,
            "grid_financial_delta": grid_financial_delta,
            "curtailment_penalty": curtailment_penalty,
            "curtailment_penalty_rate": curtailment_rate,
            "curtailment_price_reference": curtailment_price_reference,
            "curtailment_price_sensitivity": curtailment_price_sensitivity,
            "battery_degradation_penalty": battery_degradation_penalty,
            "grid_exchange_penalty": grid_exchange_penalty,
            "blackout": blackout,
            "blackout_penalty": blackout_penalty,
            "current_balance": current_balance,
            "initial_balance": initial_balance,
            "projected_balance": projected_balance,
            "balance_reserve_floor_ratio": balance_reserve_floor_ratio,
            "balance_reserve_penalty_per_unit": balance_reserve_penalty_rate,
            "soc_centering_penalty_per_unit": soc_centering_penalty_rate,
            "battery_reserve_penalty_per_kwh": battery_reserve_penalty_rate,
            "battery_reserve_floor_ratio": battery_reserve_floor_ratio,
            "battery_reserve_gap_sensitivity": battery_reserve_gap_sensitivity,
            "battery_reserve_night_boost": battery_reserve_night_boost,
            "time": time_of_day,
            "action_variation_penalty": action_variation_penalty,
            "price": price,
            "observation": obs,
            "component_results": component_results,
        }
        out.update(compute_dense_penalties(out))
        out["reward"] = compute_reward(out)

        return out

    def get_raw_obs(self, ctx: dict) -> dict:
        """
        Build a raw observation without running the full step cycle.

        Used by ``env.reset()`` to produce the initial observation.
        Steps external components and physical components with default
        setpoints (renewables at full intensity, battery idle).
        """
        step_ctx = dict(ctx)
        external_results = self._step_external_components(step_ctx)
        self._inject_external_context(step_ctx, external_results)

        default_action: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type == "generation":
                default_action[name] = {"intensity": 1.0}
            elif comp.type == "storage":
                default_action[name] = {"p_set": 0.0}
        physical_results = self._step_physical_components(step_ctx, default_action)

        obs = self._build_observation(physical_results, external_results)
        return obs

    # --- Helpers

    def _apply_action_attack(self, ctx: dict, action: dict) -> dict:
        if self.attacker is None:
            return dict(action) if isinstance(action, Mapping) else {}
        return self.attacker.attack_action(ctx, action)

    def _apply_results_attack(
        self, results: dict[str, dict], ctx: dict
    ) -> dict[str, dict]:
        if self.attacker is None:
            return results
        return self.attacker.attack_results(results, self.components, ctx)

    def _apply_observation_attack(self, obs: dict) -> dict:
        if self.attacker is None:
            return obs
        if getattr(self.attacker, "observation_attack_scope", "system") != "system":
            return obs
        return self.attacker.attack_observation(obs)

    def _step_external_components(self, ctx: dict) -> dict[str, dict]:
        results: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type != "external":
                continue
            result = comp.step(ctx, {})
            results[name] = result if isinstance(result, Mapping) else {}
        return results

    def _inject_external_context(
        self, ctx: dict, external_results: dict[str, dict]
    ) -> None:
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

    def _step_physical_components(self, ctx: dict, action: dict) -> dict[str, dict]:
        results: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type == "external":
                continue
            if comp.type in ("generation", "storage"):
                comp_action = action[name]
            else:
                comp_action = {}
            normalized = self._normalize_action(
                comp, comp_action
            )  # comp_action = setpoints
            results[name] = comp.step(ctx, normalized)
        return results

    def _normalize_action(self, comp: Any, raw: Any) -> dict[str, float]:
        """Prepare the setpoints for the corresponding component."""
        if isinstance(raw, Mapping):
            return {key: self._to_float(value) for key, value in raw.items()}

        value = self._to_float(raw)
        if comp.type == "generation":
            return {"intensity": value}
        if comp.type == "storage":
            return {"p_set": value}

        return {}

    @staticmethod
    def _to_float(value: Any) -> float:
        if isinstance(value, np.ndarray):
            return float(value[0])
        return float(value)

    def _sum_by_type(
        self, results: dict[str, dict], comp_type: str, field: str = "power"
    ) -> float:
        total = 0.0
        for name, comp in self.components.items():
            if comp.type != comp_type:
                continue
            result = results[name]
            val = result[field]
            total += self._to_float(val)
        return total

    def _extract_price(self, external_results: dict[str, dict]) -> float:
        for data in external_results.values():
            if isinstance(data, Mapping) and "price" in data:
                return float(data["price"])
        return 0.0

    def _build_observation(
        self,
        physical_results: dict[str, dict],
        external_results: dict[str, dict],
    ) -> dict:
        """Build the raw observation dict from component step results."""
        obs: dict[str, Any] = {}
        for name, comp in self.components.items():
            if comp.type == "external":
                data = external_results[name]
                obs[name] = dict(data)
                continue

            result = physical_results[name]
            if comp.type == "storage":
                obs[name] = {
                    "power": self._to_float(result["power"]),
                    "soc": self._to_float(result["soc"]),
                    "max_charge_kw": float(comp.max_charge_kw),
                    "max_discharge_kw": float(comp.max_discharge_kw),
                    "capacity_kwh": float(comp.capacity_kwh),
                    "efficiency": float(comp.efficiency),
                    "full_soc_threshold": float(comp.config["full_soc_threshold"]),
                    "min_discharge_soc": float(comp.config["min_discharge_soc"]),
                }
            elif comp.type == "generation":
                obs[name] = {
                    "power": self._to_float(result["power"]),
                    "available_power": self._to_float(result["available_power"]),
                }
            else:
                obs[name] = {
                    "power": self._to_float(result["power"]),
                }
        return obs

    def _action_variation_penalty(
        self, action: dict, previous_action: dict | None
    ) -> float:
        variation_rate = float(self.penalties["action_variation_penalty_per_unit"])
        if variation_rate <= 0.0:
            return 0.0
        if not previous_action:
            return 0.0

        current_vec, bounds_vec = self._flatten_action(action)
        previous_vec, previous_bounds = self._flatten_action(previous_action)
        if current_vec.size == 0 or previous_vec.size == 0:
            return 0.0
        if (
            current_vec.shape != previous_vec.shape
            or bounds_vec.shape != previous_bounds.shape
        ):
            return 0.0

        scale = np.maximum(bounds_vec, 1e-6)
        normalized_delta = np.abs(current_vec - previous_vec) / scale
        return variation_rate * float(np.mean(normalized_delta))

    def _flatten_action(self, action: dict) -> tuple[np.ndarray, np.ndarray]:
        values: list[float] = []
        bounds: list[float] = []

        def _extract_values(val):
            arr = np.asarray(val, dtype=np.float32).reshape(-1)
            return arr.tolist()

        for name in sorted(action.keys()):
            sub = action[name]
            if not isinstance(sub, dict):
                continue

            if name == "grid":
                for key in sorted(sub.keys()):
                    if key == "p_set":
                        values.extend(_extract_values(sub[key]))
                        bounds.extend([self.max_export_kw + self.max_import_kw])
            elif name in self.components:
                comp = self.components[name]
                for key in sorted(sub.keys()):
                    if comp.type == "generation" and key == "intensity":
                        values.extend(_extract_values(sub[key]))
                        bounds.extend([1.0])
                    elif comp.type == "storage" and key == "p_set":
                        values.extend(_extract_values(sub[key]))
                        bounds.extend([comp.max_charge_kw + comp.max_discharge_kw])

        return np.asarray(values, dtype=np.float32), np.asarray(
            bounds, dtype=np.float32
        )
