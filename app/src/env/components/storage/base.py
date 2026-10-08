from typing import ClassVar

from app.src.env.components.base import BaseComponent


class BaseESSComponent(BaseComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {
        "power": (-1e4, 1e4),
        "soc": (0, 1),
        "max_charge_kw": (0, 1e4),
        "max_discharge_kw": (0, 1e4),
        "capacity_kwh": (0, 1e4),
        "efficiency": (0, 1),
        "full_soc_threshold": (0, 1),
        "min_discharge_soc": (0, 1),
    }

    def __init__(
        self,
        name: str,
        config=None,
    ):
        super().__init__(name, type="storage", config=config)

        capacity_kwh = self.config["capacity_kwh"]
        efficiency = self.config["efficiency"]
        max_charge_kw = self.config["max_charge_kw"]
        max_discharge_kw = self.config["max_discharge_kw"]
        soc = self.config["init_soc"]

        if capacity_kwh <= 0:
            raise ValueError("capacity_kwh must be > 0")
        if not 0 < efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1]")
        if max_charge_kw < 0:
            raise ValueError("max_charge_kw must be >= 0")
        if max_discharge_kw < 0:
            raise ValueError("max_discharge_kw must be >= 0")
        if not 0 <= soc <= 1:
            raise ValueError("soc must be in [0, 1]")

        self.capacity_kwh = float(capacity_kwh)
        self.soc = float(soc)
        self.efficiency = float(efficiency)
        self.max_charge_kw = float(max_charge_kw)
        self.max_discharge_kw = float(max_discharge_kw)
        self.min_discharge_soc = float(self.config["min_discharge_soc"])
        self.full_soc_threshold = float(self.config["full_soc_threshold"])

    @property
    def soc_kwh(self) -> float:
        return self.soc * self.capacity_kwh

    def _clamp_soc(self) -> None:
        self.soc = min(max(self.soc, 0.0), self.full_soc_threshold)
