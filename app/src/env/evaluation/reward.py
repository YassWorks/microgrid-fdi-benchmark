from typing import Any


def compute_reward(out: dict[str, Any]) -> float:
    return (
        out["grid_financial_delta"]
        - out["curtailment_penalty"]
        - out["battery_degradation_penalty"]
        - out["grid_exchange_penalty"]
    )
