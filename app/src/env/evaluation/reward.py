from typing import Any


def compute_reward(out: dict[str, Any]) -> float:
    price = float(out["price"])
    curtailment_rate = float(out["curtailment_penalty_rate"])
    curtailment_price_reference = float(out["curtailment_price_reference"])
    curtailment_price_sensitivity = float(
        out["curtailment_price_sensitivity"]
    )

    price_multiplier = 1.0
    if curtailment_price_reference > 0:
        price_multiplier += curtailment_price_sensitivity * max(
            0.0, (price / curtailment_price_reference) - 1.0
        )

    contextual_curtailment_penalty = (
        float(out["curtailed_kwh"]) * curtailment_rate * price_multiplier
    )

    return (
        float(out["grid_financial_delta"])
        - contextual_curtailment_penalty
        - float(out["battery_degradation_penalty"])
        - float(out["grid_exchange_penalty"])
        - float(out["action_variation_penalty"])
    )
