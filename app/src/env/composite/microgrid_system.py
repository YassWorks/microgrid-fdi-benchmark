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

    def reset(self, ctx: dict) -> None:
        """Reset all components to their initial state."""
        for comp in self.components.values():
            comp.reset(ctx)

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        """Execute one simulation step with the given action."""
        # 1. EMS decision (assumes caller does ems.decide(obs) and passes in the action here)
        routing, setpoints = action.get("routing", {}), action.get("setpoints", {})
        if not routing or not setpoints:
            raise ValueError("Action must include 'routing' and 'setpoints' keys")

        # 2. first attack surface: attack on EMS decision
        routing, setpoints = (
            self.attacker.attack_action(ctx, action)
            if self.attacker
            else (routing, setpoints)
        )

        # 3. applying EMS decision
        results = self._step_components(ctx, setpoints)

        # 4. second attack surface: attack on component outputs
        results = (
            self.attacker.attack_results(results, self.components, ctx)
            if self.attacker
            else results
        )

        # 5. fix whatever the EMS messed up to ensure physical consistency
        out = self._stabilize(results, routing)

        # 6. build observation
        obs = self.build_observation_from_system(ctx)

        # 7. third attack surface: observation attack
        obs = self.attacker.attack_observation(obs) if self.attacker else obs

        # 8. compute reward
        out["observation"] = obs
        out["reward"] = compute_reward(out)

        return out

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
            comp_setpoints = setpoints.get(name, {})
            results[name] = comp.step(ctx, comp_setpoints)
        return results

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
            result = comp.step(ctx, {})
            obs[name] = {"power": result["power"], "type": comp.type}
            if comp.type == "storage":
                obs[name]["soc"] = comp.soc
        return obs

    def _stabilize(self, results: dict, routing: dict) -> dict[str, Any]:
        """Ensure physical consistency by balancing generation and demand."""
        raise NotImplementedError

        # return must match this:

        # return {
        #     "generation": generation,
        #     "load_demand": load_demand,
        #     "allocated": allocated,
        #     "curtailed_kwh": curtailed,
        #     "unmet_load_kwh": unmet_load,
        #     "needed_import_kwh": needed_import,
        #     "excess_export_kwh": excess_export,
        #     "grid_balance_delta": export_revenue - import_cost,
        #     "curtailment_penalty": curtailment_penalty,
        #     "load_shedding_penalty": load_shedding_penalty,
        # }
