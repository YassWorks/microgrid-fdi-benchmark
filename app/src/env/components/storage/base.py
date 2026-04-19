from app.src.env.components.base import BaseComponent


class BaseESSComponent(BaseComponent):
    """Base class for energy storage components. Implement step(ctx) for charge/discharge."""
    def __init__(
        self,
        name: str,
        config=None,
    ):
        super().__init__(name, type="storage", config=config)
        
        capacity_kwh = self.config.get("capacity_kwh", 100.0)
        soc = self.config.get("init_soc", 0.5)
        efficiency = self.config.get("efficiency", 0.95)
        max_charge_kw = self.config.get("max_charge_kw", 20.0)
        max_discharge_kw = self.config.get("max_discharge_kw", 20.0)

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

    def charge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        """Charge battery. Override in subclasses if needed."""
        return 0.0

    def discharge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        """Discharge battery. Override in subclasses if needed."""
        return 0.0

    @property
    def soc_kwh(self) -> float:
        return self.soc * self.capacity_kwh

    def _clamp_soc(self) -> None:
        self.soc = min(max(self.soc, 0.0), 1.0)

    @staticmethod
    def _validate_timestep(dt_hours: float) -> None:
        if dt_hours <= 0:
            raise ValueError("dt_hours must be > 0")

    @staticmethod
    def _clamp_positive(value: float, upper: float) -> float:
        return min(max(float(value), 0.0), upper)
