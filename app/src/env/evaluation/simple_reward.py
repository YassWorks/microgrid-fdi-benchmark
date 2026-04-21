from typing import Any


def get_simple_reward(out: dict[str, Any]) -> float:
    return -abs(out["supply_demand_gap"])
