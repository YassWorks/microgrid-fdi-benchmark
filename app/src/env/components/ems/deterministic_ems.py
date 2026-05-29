from app.src.env.components.ems.base import BaseEMS
from app.src.solver.base import BaseSolver
from app.src.solver.myopic_lp import MyopicLPSolver


class DeterministicEMS(BaseEMS):
    """
    Deterministic OR-based EMS that delegates dispatch decisions to a
    configurable solver strategy (default: myopic single-step LP).
    """

    def __init__(
        self,
        component_types: dict[str, str],
        solver_type: str = "myopic_lp",
        penalties: dict | None = None,
    ):
        self.component_types = component_types
        self.solver = self._create_solver(solver_type, penalties)

    @staticmethod
    def _create_solver(solver_type: str, penalties: dict | None) -> BaseSolver:
        if solver_type == "myopic_lp":
            return MyopicLPSolver(penalties=penalties)
        raise ValueError(
            f"Unknown solver type '{solver_type}'. Available: ['myopic_lp']"
        )

    def decide(self, observation: dict) -> dict:
        result = self.solver.solve(observation, self.component_types)
        action = result["action"]
        if result.get("fallback"):
            action["_ems_fallback_reason"] = result.get("reason", "unknown")
        return action
