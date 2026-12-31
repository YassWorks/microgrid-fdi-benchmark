"""What one simulated hour looks like, without any drawing: devices, balance and readings."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.src.env.components.generation.base import BaseWindGenerationComponent

GRID = "grid"
# Cost entry that is a penalty, not money spent on operation.
PENALTY = "Load shed penalty"
# Below this a flow is numerical noise of the LP solver, not a dispatch.
IDLE_KW = 0.05
# A device "got less than it was asked" from this gap on.
MISMATCH_KW = 0.5


@dataclass(frozen=True)
class Device:
    """
    One card of the view: a device, or all devices of a kind on small windows.

    Powers are signed as seen from the bus: positive feeds the bus, negative
    draws from it. ``requested`` is the setpoint of the controller, or ``None``
    for devices without one (loads and the grid).
    """

    name: str
    kind: str
    power: float
    limit_kw: float
    requested: float | None = None
    available: float | None = None
    capacity_kwh: float = 0.0
    soc: float | None = None
    min_soc: float = 0.0
    count: int = 1

    @property
    def idle(self) -> bool:
        return abs(self.power) < IDLE_KW

    @property
    def overridden(self) -> bool:
        return (
            self.requested is not None
            and abs(self.requested - self.power) > MISMATCH_KW
        )


@dataclass(frozen=True)
class Reading:
    """A sensor quantity: the real value and the one the controller received."""

    label: str
    real: float
    seen: float
    unit: str

    @property
    def error(self) -> float:
        return (self.seen - self.real) / self.real if abs(self.real) > 1e-6 else 0.0


@dataclass(frozen=True)
class Snapshot:
    """One dispatched hour. ``hour`` is the index of the hour the flows belong to."""

    hour: int
    devices: list[Device]
    sources: dict[str, float]
    sinks: dict[str, float]
    unserved: float
    charging_cut: float
    price: float
    costs: dict[str, float]
    weather: dict[str, float]
    readings: list[Reading]
    worst_error: float

    @property
    def demand(self) -> float:
        return self.sinks["load"]

    @property
    def renewables(self) -> float:
        return self.sources["solar"] + self.sources["wind"]

    @property
    def grid_power(self) -> float:
        return self.sources["grid"] - self.sinks["grid"]

    @property
    def curtailed(self) -> float:
        """Available generation that was not used."""
        return sum(
            d.available - d.power for d in self.devices if d.available is not None
        )

    @property
    def operating_cost(self) -> float:
        """Cost of the hour without the penalty for shed load, as reported in the paper."""
        return sum(v for name, v in self.costs.items() if name != PENALTY)

    @property
    def stored_share(self) -> float:
        batteries = [d for d in self.devices if d.soc is not None]
        capacity = sum(d.capacity_kwh for d in batteries)
        return (
            sum(d.soc * d.capacity_kwh for d in batteries) / capacity
            if capacity
            else 0.0
        )


def scalar(value: Any) -> float:
    """Float from a number or a one-element array."""
    return float(np.asarray(value).reshape(-1)[0])


def kind_of(comp: Any) -> str:
    if comp.type == "generation":
        return "wind" if isinstance(comp, BaseWindGenerationComponent) else "solar"
    return {"storage": "battery", "load": "load"}[comp.type]


def build_snapshot(
    components: dict[str, Any],
    grid_limits: tuple[float, float],
    action: dict,
    out: dict,
    hour: int,
    readings: tuple[dict, dict] | None = None,
) -> Snapshot:
    """
    Snapshot of the hour that ``MicrogridSystem.step`` returned as ``out``.

    Curtailment at the export limit is decided for the generation as a whole,
    so it is shared between the generators in proportion to their power. With
    that, sources plus unserved load equal sinks.
    """
    results = out["component_results"]
    generated = sum(
        scalar(results[name]["power"])
        for name, comp in components.items()
        if comp.type == "generation"
    )
    kept = 1.0 - scalar(out["curtailed_kwh"]) / generated if generated > 0 else 1.0

    devices = []
    for name, comp in components.items():
        if comp.type == "external":
            continue
        kind = kind_of(comp)
        power = scalar(results[name]["power"])
        setpoint = action.get(name) or {}
        label = name.replace("_", " ").capitalize()
        if comp.type == "generation":
            available = scalar(results[name]["available_power"])
            intensity = float(np.clip(scalar(setpoint.get("intensity", 1.0)), 0, 1))
            devices.append(
                Device(
                    label,
                    kind,
                    power * kept,
                    comp.capacity_kw,
                    requested=intensity * available,
                    available=available,
                )
            )
        elif comp.type == "storage":
            devices.append(
                Device(
                    label,
                    kind,
                    power,
                    max(comp.max_charge_kw, comp.max_discharge_kw),
                    requested=scalar(setpoint.get("p_set", 0.0)),
                    capacity_kwh=comp.capacity_kwh,
                    soc=scalar(results[name]["soc"]),
                    min_soc=comp.min_discharge_soc,
                )
            )
        else:
            devices.append(Device(label, kind, -power, power))

    grid_power = scalar(out["grid_power"])
    limit = grid_limits[0] if grid_power >= 0 else grid_limits[1]
    devices.append(Device("Grid", GRID, grid_power, limit))

    def total(kind: str, sign: int) -> float:
        return sum(max(0.0, sign * d.power) for d in devices if d.kind == kind)

    real, seen = readings or ({}, {})
    return Snapshot(
        hour=hour,
        devices=devices,
        sources={k: total(k, 1) for k in ("solar", "wind", "battery", GRID)},
        sinks={
            **{k: total(k, -1) for k in ("load", "battery", GRID)},
            "spilled": scalar(out["spilled_kwh"]),
        },
        unserved=scalar(out["unserved_kwh"]),
        # Only plants with a charge interlock report this
        charging_cut=scalar(out.get("interlock_kwh", 0.0)),
        price=scalar(out["price"]),
        costs={
            "Energy": scalar(out["energy_cost"]),
            "Grid fee": scalar(out["grid_fee"]),
            "Battery wear": scalar(out["battery_wear"]),
            PENALTY: scalar(out["unserved_cost"]),
        },
        weather={k: scalar(v) for k, v in real.get("weather", {}).items()},
        readings=_summarize_readings(components, real, seen),
        worst_error=_worst_error(real, seen),
    )


def merge_devices(devices: list[Device]) -> Device:
    """One card for several devices of the same kind."""
    first = devices[0]
    capacity = sum(d.capacity_kwh for d in devices)
    return Device(
        name=first.name.rsplit(" ", 1)[0],
        kind=first.kind,
        power=sum(d.power for d in devices),
        limit_kw=sum(d.limit_kw for d in devices),
        requested=None
        if first.requested is None
        else sum(d.requested for d in devices),
        available=None
        if first.available is None
        else sum(d.available for d in devices),
        capacity_kwh=capacity,
        soc=None
        if first.soc is None
        else sum(d.soc * d.capacity_kwh for d in devices) / capacity,
        min_soc=min(d.min_soc for d in devices),
        count=len(devices),
    )


def _summarize_readings(components: dict, real: dict, seen: dict) -> list[Reading]:
    """Totals of the readings the controller plans with."""
    if not real:
        return []

    def total(obs: dict, comp_type: str, key: str) -> float:
        return sum(
            scalar(obs[name][key]) * getattr(comp, "capacity_kwh", 1.0)
            for name, comp in components.items()
            if comp.type == comp_type
        )

    def price(obs: dict) -> float:
        return next(scalar(v["price"]) for v in obs.values() if _has(v, "price"))

    rows = [
        ("Demand", "load", "power", "kW"),
        ("Renewables", "generation", "available_power", "kW"),
        ("Stored (start)", "storage", "soc", "kWh"),
    ]
    summary = [
        Reading(label, total(real, kind, key), total(seen, kind, key), unit)
        for label, kind, key, unit in rows
    ]
    return [*summary, Reading("Price", price(real), price(seen), "$/kWh")]


def _has(readings: Any, key: str) -> bool:
    return isinstance(readings, dict) and key in readings


def _worst_error(real: dict, seen: dict) -> float:
    """Largest relative error on any single sensor."""
    worst = 0.0
    for name, readings in real.items():
        if not isinstance(readings, dict):
            continue
        for key, value in readings.items():
            value = scalar(value)
            if abs(value) > 1e-6:
                worst = max(worst, abs(scalar(seen[name][key]) / value - 1.0))
    return worst
