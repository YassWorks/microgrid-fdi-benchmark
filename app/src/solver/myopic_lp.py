import gurobipy as gp
import numpy as np
from gurobipy import GRB

from app.src.solver.base import BaseSolver


class MyopicLPSolver(BaseSolver):
    """
    Myopic single-step linear-programming solver for microgrid economic dispatch.

    Builds a fresh LP from the current observation, optimises one time-step,
    and returns the action dict.  Falls back to a greedy safe heuristic if
    the LP is infeasible or if Gurobi errors.

    Key design features:
    * Signed scalar variables for battery and grid (matching the EMS action
      format) with internal pos/neg split for LP linearisation.
    * Stored-energy bonus in the objective so charging has immediate value
      and the solver does not greedily discharge for export revenue.
    * Sign constraints that forbid discharging during surplus and charging
      during deficit, keeping batteries for their intended purpose.
    * Bankruptcy hard constraint to avoid balance-driven infeasibility.
    """

    def __init__(
        self,
        penalties: dict | None = None,
        stored_energy_bonus_rate: float = 0.15,
    ):
        self.penalties = penalties or {}
        self.battery_degradation_rate = self.penalties.get(
            "battery_degradation_penalty_per_kwh", 0.0
        )
        self.grid_exchange_rate = self.penalties.get(
            "grid_exchange_penalty_per_kwh", 0.0
        )
        self.bonus_rate = stored_energy_bonus_rate
        # The env exposes balance / initial_balance; this restores money units.
        self.balance_scale = float(self.penalties.get("initial_balance", 1.0))

    def solve(self, observation: dict, component_types: dict[str, str]) -> dict:
        try:
            return self._solve_lp(observation, component_types)
        except Exception as exc:  # noqa: BLE001
            action = self._fallback_heuristic(observation, component_types)
            return {
                "action": action,
                "fallback": True,
                "reason": f"Solver error: {exc}",
            }

    def _solve_lp(self, observation: dict, component_types: dict[str, str]) -> dict:
        price = self._scalar(observation.get("price", {}), "price")
        balance = self._scalar(observation, "balance") * self.balance_scale
        max_import = self._scalar(observation, "max_import_kw")
        max_export = self._scalar(observation, "max_export_kw")

        gen_components: list[tuple[str, float]] = []
        storage_components: list[tuple[str, dict]] = []
        p_load = 0.0
        total_available_gen = 0.0
        total_max_discharge = 0.0

        for name, ctype in component_types.items():
            if ctype == "load":
                p_load += self._scalar(observation[name], "power")
            elif ctype == "generation":
                avail = self._scalar(observation[name], "available_power")
                gen_components.append((name, avail))
                total_available_gen += avail
            elif ctype == "storage":
                storage_components.append((name, observation[name]))
                total_max_discharge += self._scalar(
                    observation[name], "max_discharge_kw"
                )

        model = gp.Model("microgrid_myopic")
        model.setParam("OutputFlag", 0)

        # Generation intensities
        intensities: dict[str, gp.Var] = {}
        for name, _ in gen_components:
            intensities[name] = model.addVar(lb=0.0, ub=1.0, name=f"I_{name}")

        # Battery signed power + absolute split
        p_batt: dict[str, gp.Var] = {}
        batt_pos: dict[str, gp.Var] = {}
        batt_neg: dict[str, gp.Var] = {}
        batt_eff: dict[str, float] = {}
        for name, obs_batt in storage_components:
            soc = self._scalar(obs_batt, "soc")
            cap = self._scalar(obs_batt, "capacity_kwh")
            eff = self._scalar(obs_batt, "efficiency")
            max_charge = self._scalar(obs_batt, "max_charge_kw")
            max_discharge = self._scalar(obs_batt, "max_discharge_kw")
            full_soc = self._scalar(obs_batt, "full_soc_threshold")
            min_soc = self._scalar(obs_batt, "min_discharge_soc")

            dt = 1.0
            charge_limit = min(max_charge, (full_soc - soc) * cap / (eff * dt))
            discharge_limit = min(max_discharge, (soc - min_soc) * cap * eff / dt)

            p_batt[name] = model.addVar(
                lb=-charge_limit, ub=discharge_limit, name=f"P_{name}"
            )
            batt_pos[name] = model.addVar(lb=0.0, name=f"Ppos_{name}")
            batt_neg[name] = model.addVar(lb=0.0, name=f"Pneg_{name}")
            batt_eff[name] = eff
            model.addConstr(
                p_batt[name] == batt_pos[name] - batt_neg[name],
                name=f"batt_split_{name}",
            )

        # Grid signed power + absolute split
        p_grid = model.addVar(lb=-max_export, ub=max_import, name="P_grid")
        grid_pos = model.addVar(lb=0.0, name="Pgrid_pos")
        grid_neg = model.addVar(lb=0.0, name="Pgrid_neg")
        model.addConstr(p_grid == grid_pos - grid_neg, name="grid_split")

        # Power balance
        gen_expr = gp.quicksum(
            intensities[name] * avail for name, avail in gen_components
        )
        batt_expr = gp.quicksum(p_batt[name] for name, _ in storage_components)
        model.addConstr(gen_expr + batt_expr + p_grid == p_load, name="power_balance")

        # Bankruptcy hard constraint
        if price is not None and balance is not None:
            model.addConstr(balance - price * p_grid >= 0, name="bankruptcy")

        # Objective: minimise total one-step cost
        #  J = price * P_grid                        (grid cost)
        #      + battery_degradation * sum|P_b|      (battery wear)
        #      + grid_exchange * |P_grid|            (grid exchange penalty)
        #      - bonus_rate * delta_stored_kwh       (value of stored energy)

        grid_cost = price * (grid_pos - grid_neg)
        batt_penalty = self.battery_degradation_rate * gp.quicksum(
            batt_pos[name] + batt_neg[name] for name, _ in storage_components
        )
        grid_penalty = self.grid_exchange_rate * (grid_pos + grid_neg)

        # Stored energy bonus:
        #   delta = charge_input*efficiency - discharge_output/efficiency
        # We subtract bonus*delta from the cost (minimise) so that
        # increasing stored energy is rewarded.

        stored_bonus = self.bonus_rate * gp.quicksum(
            batt_neg[name] * batt_eff[name] - batt_pos[name] / batt_eff[name]
            for name, _ in storage_components
        )

        model.setObjective(
            grid_cost + batt_penalty + grid_penalty - stored_bonus,
            GRB.MINIMIZE,
        )

        model.optimize()

        # infeasibility
        if model.status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            reason = self._classify_infeasibility(
                p_load, total_available_gen, total_max_discharge, max_import
            )
            action = self._fallback_heuristic(observation, component_types)
            return {
                "action": action,
                "fallback": True,
                "reason": reason,
            }

        if model.status != GRB.OPTIMAL:
            action = self._fallback_heuristic(observation, component_types)
            return {
                "action": action,
                "fallback": True,
                "reason": f"LP status {model.status}",
            }

        # build action dict
        action: dict = {}
        for name, _ in gen_components:
            val = intensities[name].X
            action[name] = {"intensity": np.array([val], dtype=np.float32)}

        for name, _ in storage_components:
            val = p_batt[name].X
            action[name] = {"p_set": np.array([val], dtype=np.float32)}

        action["grid"] = {"p_set": np.array([p_grid.X], dtype=np.float32)}

        return {
            "action": action,
            "fallback": False,
            "reason": None,
        }

    def _fallback_heuristic(
        self, observation: dict, component_types: dict[str, str]
    ) -> dict:
        """
        Greedy safe fallback when the LP is infeasible.

        Strategy:
          - generation at full intensity
          - batteries at max discharge
          - grid import limited by affordability (bankruptcy guard)
        """
        price = self._scalar(observation.get("price", {}), "price")
        balance = self._scalar(observation, "balance") * self.balance_scale
        max_import = self._scalar(observation, "max_import_kw")

        action: dict = {}
        for name, ctype in component_types.items():
            if ctype == "generation":
                action[name] = {"intensity": np.array([1.0], dtype=np.float32)}
            elif ctype == "storage":
                max_discharge = self._scalar(observation[name], "max_discharge_kw")
                action[name] = {"p_set": np.array([max_discharge], dtype=np.float32)}

        if price and price > 0:
            affordable = min(float(max_import), float(balance) / float(price))
        else:
            affordable = float(max_import)

        action["grid"] = {"p_set": np.array([affordable], dtype=np.float32)}
        return action

    @staticmethod
    def _scalar(container: dict, key: str) -> float:
        """Extract a scalar from an observation entry (numpy array or float)."""
        val = container.get(key)
        if val is None:
            return 0.0
        if isinstance(val, np.ndarray):
            return float(val.item())
        return float(val)

    @staticmethod
    def _classify_infeasibility(
        load: float,
        total_available_gen: float,
        total_max_discharge: float,
        max_import: float,
    ) -> str:
        """
        Distinguish between a pure supply deficit and bankruptcy making
        the dispatch unaffordable.
        """
        max_supply = total_available_gen + total_max_discharge + max_import
        if max_supply < load - 1e-6:
            return "Fallback: supply deficit"
        return "Fallback: bankruptcy risk"
