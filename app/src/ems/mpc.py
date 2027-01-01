import highspy
import numpy as np

from app.src.ems.base import BaseEMS
from app.src.env.components.external.base import (
    BasePriceDataComponent,
    BaseWeatherDataComponent,
)

_INF = highspy.kHighsInf

# Worst-case slack is cheaper in later hours, so the plan covers the current hour first.
_SLACK_DISCOUNT = 0.99


class MPCEMS(BaseEMS):
    """
    Model predictive control: every hour, solve a linear program over the next
    ``horizon`` hours and apply the first hour's battery setpoints.

    Forecasts come from the component models (daily profile plus the decaying
    AR(1) deviation implied by the current reading). The LP minimises the same
    hourly cost the environment charges, minus ``terminal_value`` $/kWh for the
    energy left in the batteries at the end of the horizon.

    With ``robust_epsilon > 0`` the plan must also keep the import limit when
    every reading is off by up to that relative error in the worst direction
    (load higher, generation and battery charge lower), in every hour of the
    horizon. Violations of that worst-case requirement are priced at the value
    of lost load, with the current hour served first, and a violation in the
    current hour is added to the request of every battery.

    ``persistence_scale`` multiplies the decay rates of the forecast, so a value
    other than 1 gives a planner whose forecast model is wrong.

    ``components`` are private model copies used for their parameters and
    forecast methods only; the controller sees the plant through
    ``observation`` alone.
    """

    def __init__(
        self,
        components: dict,
        costs: dict,
        max_import_kw: float,
        max_export_kw: float,
        horizon: int = 24,
        terminal_value: float = 0.16,
        robust_epsilon: float = 0.0,
        import_margin_kw: float = 0.05,
        persistence_scale: float = 1.0,
    ):
        self.horizon = int(horizon)
        self.terminal_value = float(terminal_value)
        self.robust_epsilon = float(robust_epsilon)
        self.grid_fee = float(costs["grid_fee_per_kwh"])
        self.battery_wear = float(costs["battery_wear_per_kwh"])
        self.voll = float(costs["value_of_lost_load_per_kwh"])
        self.max_import = float(max_import_kw) - float(import_margin_kw)
        self.max_export = float(max_export_kw)

        self.loads = {n: c for n, c in components.items() if c.type == "load"}
        self.gens = {n: c for n, c in components.items() if c.type == "generation"}
        self.batteries = {n: c for n, c in components.items() if c.type == "storage"}
        self.weather_name, self.weather = _single(components, BaseWeatherDataComponent)
        self.price_name, self.price = _single(components, BasePriceDataComponent)

        for process in (
            *(load.deviation for load in self.loads.values()),
            *self.weather.deviations,
            self.price.deviation,
        ):
            process.rho *= float(persistence_scale)

        self._build_model()

    def reset(self) -> None:
        # Drop the warm-start basis so an episode does not depend on the one before it.
        self._solver.clearSolver()

    def decide(self, observation: dict) -> dict:
        hour = _hour_of_day(observation)
        load, generation, price, soc = self._forecast(observation, hour)
        setpoints = self._solve(load, generation, price, soc)

        action = {
            name: {"intensity": np.array([1.0], dtype=np.float32)} for name in self.gens
        }
        for name, p_set in zip(self.batteries, setpoints, strict=True):
            action[name] = {"p_set": np.array([p_set], dtype=np.float32)}
        return action

    # --- Forecasts

    def _forecast(self, observation: dict, hour: int):
        horizon = self.horizon
        hours = hour + np.arange(horizon)

        load = np.zeros(horizon)
        for name, comp in self.loads.items():
            load += comp.forecast(_read(observation[name], "power"), hour, horizon)

        weather = self.weather.forecast(
            {
                key: _read(observation[self.weather_name], key)
                for key in ("cloud_cover", "wind_speed")
            },
            horizon,
        )
        generation = np.zeros(horizon)
        for name, comp in self.gens.items():
            forecast = np.asarray(comp.available(hours, weather), dtype=float)
            forecast[0] = _read(observation[name], "available_power")
            generation += forecast

        price = self.price.forecast(
            _read(observation[self.price_name], "price"), hour, horizon
        )
        soc = np.array([_read(observation[name], "soc") for name in self.batteries])
        return load, generation, price, soc

    # --- Linear program

    def _build_model(self) -> None:
        """
        Columns per hour k: charge c_j, discharge d_j, import, export, unserved,
        curtailed, stored energy e_j at the end of the hour, worst-case slack.
        Rows per hour k: power balance, one energy balance per battery, and the
        worst-case import requirement.
        """
        nb = len(self.batteries)
        horizon = self.horizon
        self._cols_per_hour = 3 * nb + 5
        self._rows_per_hour = nb + 2
        n_cols = horizon * self._cols_per_hour
        n_rows = horizon * self._rows_per_hour

        cost = np.zeros(n_cols)
        lower = np.zeros(n_cols)
        upper = np.full(n_cols, _INF)
        row_lower = np.zeros(n_rows)
        row_upper = np.zeros(n_rows)
        starts, index, value = [0], [], []

        batteries = list(self.batteries.values())
        for k in range(horizon):
            for j, batt in enumerate(batteries):
                upper[self._c(k, j)] = batt.max_charge_kw
                upper[self._d(k, j)] = batt.max_discharge_kw
                cost[self._c(k, j)] = cost[self._d(k, j)] = self.battery_wear
                lower[self._e(k, j)] = batt.min_discharge_soc * batt.capacity_kwh
                upper[self._e(k, j)] = batt.full_soc_threshold * batt.capacity_kwh
            upper[self._imp(k)] = self.max_import
            upper[self._exp(k)] = self.max_export
            cost[self._uns(k)] = self.voll
            cost[self._slack(k)] = self.voll * _SLACK_DISCOUNT**k

            # power balance: sum(d - c) + import - export + unserved - curtailed = load - generation
            for j in range(nb):
                index += [self._d(k, j), self._c(k, j)]
                value += [1.0, -1.0]
            index += [self._imp(k), self._exp(k), self._uns(k), self._cur(k)]
            value += [1.0, -1.0, 1.0, -1.0]
            starts.append(len(index))

            # energy balance: e_k - e_{k-1} - eff * c + d / eff = 0
            for j, batt in enumerate(batteries):
                index += [self._e(k, j), self._c(k, j), self._d(k, j)]
                value += [1.0, -batt.efficiency, 1.0 / batt.efficiency]
                if k > 0:
                    index.append(self._e(k - 1, j))
                    value.append(-1.0)
                starts.append(len(index))

            # worst case: sum(d - c) + slack >= worst-case load - generation - import limit
            for j in range(nb):
                index += [self._d(k, j), self._c(k, j)]
                value += [1.0, -1.0]
            index.append(self._slack(k))
            value.append(1.0)
            starts.append(len(index))
            row_lower[self._row_worst(k)] = -_INF
            row_upper[self._row_worst(k)] = _INF

        for j in range(nb):
            cost[self._e(horizon - 1, j)] = -self.terminal_value

        lp = highspy.HighsLp()
        lp.num_col_ = n_cols
        lp.num_row_ = n_rows
        lp.col_cost_ = cost
        lp.col_lower_ = lower
        lp.col_upper_ = upper
        lp.row_lower_ = row_lower
        lp.row_upper_ = row_upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(index, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(value, dtype=float)

        self._solver = highspy.Highs()
        self._solver.setOptionValue("output_flag", False)
        self._solver.passModel(lp)
        self._base_cost = cost

    def _solve(
        self,
        load: np.ndarray,
        generation: np.ndarray,
        price: np.ndarray,
        soc: np.ndarray,
    ) -> list[float]:
        solver = self._solver
        horizon = self.horizon
        batteries = list(self.batteries.values())
        eps = self.robust_epsilon

        cost = self._base_cost.copy()
        for k in range(horizon):
            cost[self._imp(k)] = price[k] + self.grid_fee
            cost[self._exp(k)] = -price[k] + self.grid_fee
            solver.changeColBounds(self._cur(k), 0.0, max(0.0, generation[k]))
            net_load = load[k] - generation[k]
            solver.changeRowBounds(self._row_balance(k), net_load, net_load)
            if eps > 0:
                worst = load[k] / (1.0 - eps) - generation[k] / (1.0 + eps)
                solver.changeRowBounds(
                    self._row_worst(k), worst - self.max_import, _INF
                )
        solver.changeColsCost(len(cost), np.arange(len(cost), dtype=np.int32), cost)

        for j, batt in enumerate(batteries):
            floor = batt.min_discharge_soc * batt.capacity_kwh
            ceiling = batt.full_soc_threshold * batt.capacity_kwh
            energy = float(
                np.clip(soc[j] / (1.0 + eps) * batt.capacity_kwh, floor, ceiling)
            )
            solver.changeRowBounds(self._row_energy(0, j), energy, energy)

        solver.run()
        if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            # The warm start from the last hour can stall the solver. Start over.
            solver.clearSolver()
            solver.run()
        if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"MPC LP ended with status {solver.getModelStatus()}")

        x = solver.getSolution().col_value
        setpoints = [x[self._d(0, j)] - x[self._c(0, j)] for j in range(len(batteries))]
        return _request_shortfall(setpoints, x[self._slack(0)], batteries)

    # --- Column and row indices

    def _c(self, k: int, j: int) -> int:
        return k * self._cols_per_hour + j

    def _d(self, k: int, j: int) -> int:
        return k * self._cols_per_hour + len(self.batteries) + j

    def _e(self, k: int, j: int) -> int:
        return k * self._cols_per_hour + 2 * len(self.batteries) + j

    def _imp(self, k: int) -> int:
        return k * self._cols_per_hour + 3 * len(self.batteries)

    def _exp(self, k: int) -> int:
        return self._imp(k) + 1

    def _uns(self, k: int) -> int:
        return self._imp(k) + 2

    def _cur(self, k: int) -> int:
        return self._imp(k) + 3

    def _slack(self, k: int) -> int:
        return self._imp(k) + 4

    def _row_balance(self, k: int) -> int:
        return k * self._rows_per_hour

    def _row_energy(self, k: int, j: int) -> int:
        return k * self._rows_per_hour + 1 + j

    def _row_worst(self, k: int) -> int:
        return k * self._rows_per_hour + 1 + len(self.batteries)


def _request_shortfall(
    setpoints: list[float], shortfall: float, batteries: list
) -> list[float]:
    """
    Add the current hour's worst-case shortfall to the request of every battery,
    within its power limit. A battery delivers what it physically holds, so
    energy that a falsified state-of-charge reading hides is still used,
    whichever battery holds it.
    """
    if shortfall <= 0:
        return setpoints
    return [
        min(battery.max_discharge_kw, setpoint + shortfall)
        for setpoint, battery in zip(setpoints, batteries, strict=True)
    ]


def _single(components: dict, cls: type):
    matches = [(n, c) for n, c in components.items() if isinstance(c, cls)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {cls.__name__}, got {len(matches)}")
    return matches[0]


def _read(readings: dict, key: str) -> float:
    return float(np.asarray(readings[key]).reshape(-1)[0])


def _hour_of_day(observation: dict) -> int:
    angle = np.arctan2(_read(observation, "hour_sin"), _read(observation, "hour_cos"))
    return int(np.rint(angle / (2 * np.pi) * 24)) % 24
