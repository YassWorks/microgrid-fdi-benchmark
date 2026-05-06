import time
import logging
from functools import wraps
from typing import Any, Callable

from prometheus_client import Counter, Gauge, Histogram, start_http_server


logger = logging.getLogger(__name__)


_NAMESPACE = "microgrid"


class Monitoring:
    episodes_total = Counter(
        f"{_NAMESPACE}_episodes_total",
        "Total number of environment episodes started",
        namespace=_NAMESPACE,
    )

    episode_terminations_total = Counter(
        f"{_NAMESPACE}_episode_terminations_total",
        "Episode terminations by reason",
        labelnames=["reason"],
        namespace=_NAMESPACE,
    )

    steps_total = Counter(
        f"{_NAMESPACE}_steps_total",
        "Total number of simulation steps executed",
        namespace=_NAMESPACE,
    )

    step_duration_seconds = Histogram(
        f"{_NAMESPACE}_step_duration_seconds",
        "Time spent per simulation step",
        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
        namespace=_NAMESPACE,
    )

    balance = Gauge(
        f"{_NAMESPACE}_balance",
        "Current financial balance ($)",
        namespace=_NAMESPACE,
    )

    reward = Histogram(
        f"{_NAMESPACE}_reward",
        "Reward per step",
        buckets=(-100, -50, -20, -10, -5, -1, 0, 1, 5, 10, 20, 50, 100),
        namespace=_NAMESPACE,
    )

    grid_financial_delta = Histogram(
        f"{_NAMESPACE}_grid_financial_delta",
        "Grid financial delta per step ($)",
        buckets=(-50, -20, -10, -5, -1, 0, 1, 5, 10, 20, 50),
        namespace=_NAMESPACE,
    )

    curtailment_penalty = Histogram(
        f"{_NAMESPACE}_curtailment_penalty",
        "Curtailment penalty per step ($)",
        buckets=(0, 0.5, 1, 2, 5, 10, 20, 50, 100),
        namespace=_NAMESPACE,
    )

    load_shedding_penalty = Histogram(
        f"{_NAMESPACE}_load_shedding_penalty",
        "Load shedding penalty per step ($)",
        buckets=(0, 0.5, 1, 2, 5, 10, 20, 50, 100),
        namespace=_NAMESPACE,
    )

    generation_power = Gauge(
        f"{_NAMESPACE}_generation_power",
        "Current generation output (kW)",
        labelnames=["component"],
        namespace=_NAMESPACE,
    )

    load_demand = Gauge(
        f"{_NAMESPACE}_load_demand",
        "Current load demand (kW)",
        labelnames=["component"],
        namespace=_NAMESPACE,
    )

    battery_soc = Gauge(
        f"{_NAMESPACE}_battery_soc",
        "Battery state of charge (0-1)",
        labelnames=["component"],
        namespace=_NAMESPACE,
    )

    needed_import_kwh = Gauge(
        f"{_NAMESPACE}_needed_import_kwh",
        "Energy needed from grid import (kWh)",
        namespace=_NAMESPACE,
    )

    excess_export_kwh = Gauge(
        f"{_NAMESPACE}_excess_export_kwh",
        "Excess energy exported to grid (kWh)",
        namespace=_NAMESPACE,
    )

    curtailed_kwh = Gauge(
        f"{_NAMESPACE}_curtailed_kwh",
        "Curtailed energy (kWh)",
        namespace=_NAMESPACE,
    )

    unmet_load_kwh = Gauge(
        f"{_NAMESPACE}_unmet_load_kwh",
        "Unmet load energy (kWh)",
        namespace=_NAMESPACE,
    )

    attacks_total = Counter(
        f"{_NAMESPACE}_attacks_total",
        "Total attacker interventions by surface",
        labelnames=["surface"],
        namespace=_NAMESPACE,
    )

    ems_decision_duration_seconds = Histogram(
        f"{_NAMESPACE}_ems_decision_duration_seconds",
        "Time spent on EMS decision",
        buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1),
        namespace=_NAMESPACE,
    )

    component_step_duration_seconds = Histogram(
        f"{_NAMESPACE}_component_step_duration_seconds",
        "Time spent per component step",
        labelnames=["component"],
        buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1),
        namespace=_NAMESPACE,
    )

    electricity_price = Gauge(
        f"{_NAMESPACE}_electricity_price",
        "Current electricity price ($/kWh)",
        namespace=_NAMESPACE,
    )

    _server_started = False

    @classmethod
    def start_metrics_server(cls, port: int = 8000) -> None:
        if cls._server_started:
            logger.info("Metrics server already running on port %d", port)
            return
        start_http_server(port)
        cls._server_started = True
        logger.info("Prometheus metrics server started on port %d", port)

    @classmethod
    def time_step(cls) -> Any:
        return cls.step_duration_seconds.time()

    @classmethod
    def time_ems_decision(cls) -> Any:
        return cls.ems_decision_duration_seconds.time()

    @classmethod
    def time_component_step(cls, component: str) -> Any:
        return cls.component_step_duration_seconds.labels(component=component).time()

    @classmethod
    def record_step(
        cls,
        *,
        reward: float,
        balance: float,
        grid_financial_delta: float,
        curtailment_penalty: float,
        load_shedding_penalty: float,
        needed_import_kwh: float,
        excess_export_kwh: float,
        curtailed_kwh: float,
        unmet_load_kwh: float,
    ) -> None:
        cls.steps_total.inc()
        cls.reward.observe(reward)
        cls.balance.set(balance)
        cls.grid_financial_delta.observe(grid_financial_delta)
        cls.curtailment_penalty.observe(curtailment_penalty)
        cls.load_shedding_penalty.observe(load_shedding_penalty)
        cls.needed_import_kwh.set(needed_import_kwh)
        cls.excess_export_kwh.set(excess_export_kwh)
        cls.curtailed_kwh.set(curtailed_kwh)
        cls.unmet_load_kwh.set(unmet_load_kwh)

    @classmethod
    def record_episode_reset(cls) -> None:
        cls.episodes_total.inc()

    @classmethod
    def record_episode_termination(cls, reason: str) -> None:
        cls.episode_terminations_total.labels(reason=reason).inc()

    @classmethod
    def record_attack(cls, surface: str) -> None:
        cls.attacks_total.labels(surface=surface).inc()

    @classmethod
    def record_generation(cls, component: str, power_kw: float) -> None:
        cls.generation_power.labels(component=component).set(power_kw)

    @classmethod
    def record_load(cls, component: str, demand_kw: float) -> None:
        cls.load_demand.labels(component=component).set(demand_kw)

    @classmethod
    def record_battery_soc(cls, component: str, soc: float) -> None:
        cls.battery_soc.labels(component=component).set(soc)

    @classmethod
    def record_price(cls, price: float) -> None:
        cls.electricity_price.set(price)


def monitor_component_step(component_name: str) -> Callable:
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, ctx: dict, setpoints: dict) -> dict:
            with Monitoring.time_component_step(component_name):
                result = func(self, ctx, setpoints)
            return result

        return wrapper

    return decorator
