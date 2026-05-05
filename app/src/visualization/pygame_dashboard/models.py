from dataclasses import dataclass, field


@dataclass(slots=True)
class PolicyPredictionSummary:
    source_label: str = "EMS"
    model_name: str | None = None
    generation_targets: tuple[tuple[str, float], ...] = ()
    storage_targets: tuple[tuple[str, float], ...] = ()
    routing_targets: tuple[str, ...] = ()
    note: str = ""


@dataclass(slots=True)
class PolicyBenchmarkTrace:
    balances: tuple[float, ...] = ()
    rewards: tuple[float, ...] = ()
    imports: tuple[float, ...] = ()
    unmet_load: tuple[float, ...] = ()


@dataclass(slots=True)
class PolicyBenchmarkResult:
    label: str
    episodes: int
    mean_return: float
    mean_final_balance: float
    mean_import_kwh: float
    mean_export_kwh: float
    mean_unmet_load_kwh: float
    mean_curtailed_kwh: float
    terminations: int
    truncations: int
    trace: PolicyBenchmarkTrace = field(default_factory=PolicyBenchmarkTrace)


@dataclass(slots=True)
class BenchmarkComparison:
    episodes: int = 0
    horizon: int = 0
    results: tuple[PolicyBenchmarkResult, ...] = ()
    note: str = ""

