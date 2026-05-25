from typing import Any


def compute_reward(out: dict[str, Any]) -> float:
    return (
        out.get("grid_financial_delta")
        - out.get("curtailment_penalty")
        - out.get("load_shedding_penalty")
    )
