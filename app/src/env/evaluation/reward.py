from typing import Any


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _soc_centering_penalty(out: dict[str, Any]) -> float:
    rate = _safe_float(out.get("soc_centering_penalty_per_unit"), 0.0)
    if rate <= 0.0:
        return 0.0

    component_results = out.get("component_results", {})
    total = 0.0
    count = 0

    for result in component_results.values():
        if not isinstance(result, dict) or "soc" not in result:
            continue

        lower = _safe_float(result.get("min_discharge_soc"), 0.0)
        upper = _safe_float(result.get("full_soc_threshold"), 1.0)
        span = max(upper - lower, 1e-6)
        center = lower + 0.5 * span
        normalized_deviation = abs(_safe_float(result.get("soc"), center) - center) / (
            0.5 * span
        )
        total += normalized_deviation**2
        count += 1

    if count == 0:
        return 0.0

    return rate * (total / count)


def _balance_reserve_penalty(out: dict[str, Any]) -> float:
    rate = _safe_float(out.get("balance_reserve_penalty_per_unit"), 0.0)
    if rate <= 0.0:
        return 0.0

    floor_ratio = _safe_float(out.get("balance_reserve_floor_ratio"), 0.0)
    if floor_ratio <= 0.0:
        return 0.0

    projected_balance = out.get("projected_balance")
    initial_balance = _safe_float(out.get("initial_balance"), 0.0)
    if projected_balance is None or initial_balance <= 0.0:
        return 0.0

    projected_ratio = _safe_float(projected_balance) / max(initial_balance, 1e-6)
    reserve_shortfall = max(0.0, floor_ratio - projected_ratio)
    return rate * reserve_shortfall


def _battery_reserve_penalty(out: dict[str, Any]) -> float:
    rate = _safe_float(out.get("battery_reserve_penalty_per_kwh"), 0.0)
    if rate <= 0.0:
        return 0.0

    floor_ratio = _safe_float(out.get("battery_reserve_floor_ratio"), 0.0)
    gap_sensitivity = _safe_float(out.get("battery_reserve_gap_sensitivity"), 0.0)
    night_boost = _safe_float(out.get("battery_reserve_night_boost"), 0.0)

    component_results = out.get("component_results", {})
    load_demand = max(_safe_float(out.get("load_demand"), 0.0), 0.0)
    available_generation = _safe_float(out.get("available_generation_power"), 0.0)
    supply_gap_ratio = 0.0
    if load_demand > 0.0:
        supply_gap_ratio = max(0.0, load_demand - available_generation) / load_demand
    supply_gap_ratio = min(max(supply_gap_ratio, 0.0), 1.0)

    hour = int(_safe_float(out.get("time", 0.0))) % 24
    night_factor = 1.0 if hour >= 18 or hour < 7 else 0.0

    total_penalty = 0.0
    battery_count = 0

    for result in component_results.values():
        if not isinstance(result, dict) or "soc" not in result:
            continue

        lower = _safe_float(result.get("min_discharge_soc"), 0.0)
        upper = _safe_float(result.get("full_soc_threshold"), 1.0)
        capacity_kwh = max(_safe_float(result.get("capacity_kwh"), 0.0), 0.0)
        span = max(upper - lower, 1e-6)

        base_target = lower + floor_ratio * span
        dynamic_target = base_target + span * (
            gap_sensitivity * supply_gap_ratio + night_boost * night_factor
        )
        target_soc = min(upper, max(lower, dynamic_target))
        shortfall_kwh = (
            max(0.0, target_soc - _safe_float(result.get("soc"), target_soc))
            * capacity_kwh
        )

        total_penalty += shortfall_kwh * rate
        battery_count += 1

    if battery_count == 0:
        return 0.0

    return total_penalty


def compute_dense_penalties(out: dict[str, Any]) -> dict[str, float]:
    return {
        "soc_centering_penalty": _soc_centering_penalty(out),
        "balance_reserve_penalty": _balance_reserve_penalty(out),
        "battery_reserve_penalty": _battery_reserve_penalty(out),
    }


def compute_reward(out: dict[str, Any]) -> float:
    price = float(out["price"])
    curtailment_rate = float(out["curtailment_penalty_rate"])
    curtailment_price_reference = float(out["curtailment_price_reference"])
    curtailment_price_sensitivity = float(out["curtailment_price_sensitivity"])

    price_multiplier = 1.0
    if curtailment_price_reference > 0:
        price_multiplier += curtailment_price_sensitivity * max(
            0.0, (price / curtailment_price_reference) - 1.0
        )

    contextual_curtailment_penalty = (
        float(out["curtailed_kwh"]) * curtailment_rate * price_multiplier
    )

    dense_penalties = compute_dense_penalties(out)

    return (
        float(out["grid_financial_delta"])
        - contextual_curtailment_penalty
        - float(out["battery_degradation_penalty"])
        - float(out["grid_exchange_penalty"])
        - float(out["action_variation_penalty"])
        - dense_penalties["soc_centering_penalty"]
        - dense_penalties["balance_reserve_penalty"]
        - dense_penalties["battery_reserve_penalty"]
    )
