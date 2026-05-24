from typing import Any
from app.src.utils.monitoring import Monitoring


def compute_reward(out: dict[str, Any]) -> float:
    return (
        out.get("grid_financial_delta", 0.0)
        - out.get("curtailment_penalty", 0.0)
        - out.get("load_shedding_penalty", 0.0)
    )
