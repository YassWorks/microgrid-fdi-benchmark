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
        self.components = components
        self.attacker = attacker
        self.penalties = penalties

    def reset(self, ctx: dict) -> None:
        pass

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        # defining the exact signature this function needs to generate
        out = {
            "reward": 0,
            "grid_financial_delta": 0,
            "observation": {},  # must be of type: dict[str, np.ndarray] (or nested dicts)
            "needed_import_kwh": 0,
            "excess_export_kwh": 0,
            "curtailment_penalty": 0,
            "load_shedding_penalty": 0,
        }
        return out

    def build_observation(self, ctx: dict) -> dict:
        # must be of type: dict[str, np.ndarray] (or nested dicts)
        pass
