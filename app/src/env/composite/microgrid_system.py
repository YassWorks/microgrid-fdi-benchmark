from typing import Any

import numpy as np

from app.src.env.components.external.base import (
    BasePriceDataComponent,
    BaseWeatherDataComponent,
)


class MicrogridSystem:
    """
    Single-bus microgrid: components, grid connection limits and cost rates.

    Power balance for every hour:
        P_generation + P_battery + P_grid + P_unserved = P_load

    Sign convention:
        * Generation  : positive  (source)
        * Battery > 0 : discharge (source)
        * Battery < 0 : charge    (sink)
        * Grid    > 0 : import    (source)
        * Grid    < 0 : export    (sink)
        * Load    > 0 : demand    (sink)

    The EMS sets generation intensity and battery power. The grid is the slack:
    it imports or exports whatever closes the balance, within its limits. A
    deficit beyond the import limit is unserved load. A surplus beyond the
    export limit is curtailed from generation; surplus that curtailment cannot
    absorb (battery discharge with nowhere to go) is spilled.

    With ``charge_interlock`` a local protection reduces battery charging before
    any load is shed, whatever the EMS requested. It only acts on charging: it
    never makes a battery discharge. With ``backup_discharge`` a local backup
    then discharges the batteries to cover what would still be shed.

    Hourly cost in $:
        price * P_grid + grid_fee * |P_grid| + battery_wear * sum|P_battery|
        + value_of_lost_load * P_unserved

    ``idle_cost`` in the step output is the cost of the same hour with every
    battery idle.
    """

    def __init__(
        self,
        components: dict,
        costs: dict,
        max_import_kw: float = 100.0,
        max_export_kw: float = 100.0,
        charge_interlock: bool = False,
        backup_discharge: bool = False,
    ):
        self.components = components
        self.grid_fee = float(costs["grid_fee_per_kwh"])
        self.battery_wear = float(costs["battery_wear_per_kwh"])
        self.value_of_lost_load = float(costs["value_of_lost_load_per_kwh"])
        self.max_import_kw = float(max_import_kw)
        self.max_export_kw = float(max_export_kw)
        self.charge_interlock = bool(charge_interlock)
        self.backup_discharge = bool(backup_discharge)

        self._weather = self._single(BaseWeatherDataComponent)
        self._price = self._single(BasePriceDataComponent)

    def reset(self, ctx: dict) -> None:
        for comp in self.components.values():
            comp.reset(ctx)

    def advance(self, ctx: dict) -> None:
        """Move every component to the hour ``ctx["time"]``."""
        for comp in self.components.values():
            comp.advance(ctx)

    def observe(self, ctx: dict) -> dict[str, dict[str, float]]:
        """True sensor readings for the current hour, before the EMS acts."""
        ctx = self._with_weather(ctx)
        return {name: comp.observe(ctx) for name, comp in self.components.items()}

    def step(self, ctx: dict, action: dict) -> dict[str, Any]:
        """Dispatch the current hour with the EMS setpoints and return flows and costs."""
        ctx = self._with_weather(ctx)
        price = float(self._price.observe(ctx)["price"])

        batteries = [c for c in self.components.values() if c.type == "storage"]
        soc_before = [battery.soc for battery in batteries]
        results: dict[str, dict] = {}
        for name, comp in self.components.items():
            if comp.type == "generation":
                setpoints = {"intensity": _scalar(action.get(name), "intensity", 1.0)}
            elif comp.type == "storage":
                setpoints = {"p_set": _scalar(action.get(name), "p_set", 0.0)}
            elif comp.type == "load":
                setpoints = {}
            else:
                continue
            results[name] = comp.step(ctx, setpoints)

        p_gen = self._sum(results, "generation")
        p_load = self._sum(results, "load")
        interlock_kw = 0.0
        if self.charge_interlock:
            deficit = p_load - p_gen - self._sum(results, "storage")
            interlock_kw = self._reduce_charging(
                ctx, results, batteries, soc_before, deficit - self.max_import_kw
            )
        backup_kw = 0.0
        if self.backup_discharge:
            deficit = p_load - p_gen - self._sum(results, "storage")
            backup_kw = self._add_discharge(
                ctx, results, batteries, soc_before, deficit - self.max_import_kw
            )
        p_battery = self._sum(results, "storage")
        battery_throughput = sum(
            abs(results[name]["power"])
            for name, comp in self.components.items()
            if comp.type == "storage"
        )

        grid_need = p_load - p_gen - p_battery
        unserved = max(0.0, grid_need - self.max_import_kw)
        surplus = max(0.0, -grid_need - self.max_export_kw)
        curtailed = min(surplus, p_gen)
        spilled = surplus - curtailed
        p_grid = float(np.clip(grid_need, -self.max_export_kw, self.max_import_kw))

        idle_need = p_load - p_gen
        idle_grid = float(np.clip(idle_need, -self.max_export_kw, self.max_import_kw))
        idle_cost = (
            price * idle_grid
            + self.grid_fee * abs(idle_grid)
            + self.value_of_lost_load * max(0.0, idle_need - self.max_import_kw)
        )

        energy_cost = price * p_grid
        grid_fee = self.grid_fee * abs(p_grid)
        battery_wear = self.battery_wear * battery_throughput
        unserved_cost = self.value_of_lost_load * unserved

        return {
            "generation": p_gen - curtailed,
            "load_demand": p_load,
            "battery_power": p_battery,
            "battery_throughput_kwh": battery_throughput,
            "grid_power": p_grid,
            "unserved_kwh": unserved,
            "curtailed_kwh": curtailed,
            "spilled_kwh": spilled,
            "interlock_kwh": interlock_kw,
            "backup_kwh": backup_kw,
            "price": price,
            "energy_cost": energy_cost,
            "grid_fee": grid_fee,
            "battery_wear": battery_wear,
            "unserved_cost": unserved_cost,
            "operating_cost": energy_cost + grid_fee + battery_wear,
            "cost": energy_cost + grid_fee + battery_wear + unserved_cost,
            "idle_cost": idle_cost,
            "component_results": results,
        }

    # --- Helpers

    def _reduce_charging(
        self,
        ctx: dict,
        results: dict[str, dict],
        batteries: list,
        soc_before: list[float],
        excess_kw: float,
    ) -> float:
        """
        Cut battery charging by up to ``excess_kw``, shared in proportion to the
        charging power, and return the cut. ``results`` is updated in place.
        """
        charging = [
            (battery, soc, -results[battery.name]["power"])
            for battery, soc in zip(batteries, soc_before, strict=True)
            if results[battery.name]["power"] < 0
        ]
        total = sum(power for _, _, power in charging)
        if excess_kw <= 0 or total <= 0:
            return 0.0
        cut = min(excess_kw, total)
        for battery, soc, power in charging:
            battery.soc = soc
            results[battery.name] = battery.step(
                ctx, {"p_set": -power * (1.0 - cut / total)}
            )
        return cut

    def _add_discharge(
        self,
        ctx: dict,
        results: dict[str, dict],
        batteries: list,
        soc_before: list[float],
        excess_kw: float,
    ) -> float:
        """
        Raise battery power by up to ``excess_kw``, one battery after the other,
        and return the power added. ``results`` is updated in place.
        """
        added = 0.0
        for battery, soc in zip(batteries, soc_before, strict=True):
            missing = excess_kw - added
            if missing <= 1e-9:
                break
            power = results[battery.name]["power"]
            battery.soc = soc
            results[battery.name] = battery.step(ctx, {"p_set": power + missing})
            added += results[battery.name]["power"] - power
        return added

    def _single(self, cls: type):
        matches = [c for c in self.components.values() if isinstance(c, cls)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {cls.__name__}, got {len(matches)}")
        return matches[0]

    def _with_weather(self, ctx: dict) -> dict:
        ctx = dict(ctx)
        ctx["weather"] = self._weather.observe(ctx)
        return ctx

    def _sum(self, results: dict[str, dict], comp_type: str) -> float:
        return sum(
            float(results[name]["power"])
            for name, comp in self.components.items()
            if comp.type == comp_type
        )


def _scalar(setpoints: Any, key: str, default: float) -> float:
    if setpoints is None or key not in setpoints:
        return default
    return float(np.asarray(setpoints[key]).reshape(-1)[0])
