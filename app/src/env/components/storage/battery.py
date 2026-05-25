from app.src.env.components.storage.base import BaseESSComponent
from app.src.utils.monitoring import Monitoring, monitor_component_step


class Battery(BaseESSComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name=name, config=config)

    def reset(self, ctx: dict) -> None:
        init_soc = self.config.get("init_soc", 0.5)
        self.soc = float(init_soc)

    @monitor_component_step("battery")
    def step(self, ctx: dict, setpoints: dict) -> dict:
        charge_kw = setpoints.get("charge_power", 0.0)
        discharge_kw = setpoints.get("discharge_power", 0.0)

        dt_hours = ctx.get("dt_hours", 1.0)

        actual_charge = self.apply_charge(charge_kw, dt_hours)
        actual_discharge = self.apply_discharge(discharge_kw, dt_hours)

        Monitoring.record_battery_soc(self.name, self.soc)

        return {
            "power": actual_discharge - actual_charge,
            "charge_power": actual_charge,
            "discharge_power": actual_discharge,
            "soc": self.soc,
        }

    def apply_charge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        requested_kw = min(max(float(requested_kw), 0.0), self.max_charge_kw)
        if requested_kw == 0:
            return 0.0

        available_room_kwh = (1.0 - self.soc) * self.capacity_kwh
        if available_room_kwh <= 0:
            return 0.0

        requested_input_kwh = requested_kw * dt_hours
        requested_stored_kwh = requested_input_kwh * self.efficiency
        actual_stored_kwh = min(requested_stored_kwh, available_room_kwh)
        actual_input_kwh = actual_stored_kwh / self.efficiency

        self.soc += actual_stored_kwh / self.capacity_kwh
        self._clamp_soc()

        return actual_input_kwh / dt_hours

    def apply_discharge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        requested_kw = min(max(float(requested_kw), 0.0), self.max_discharge_kw)
        if requested_kw == 0:
            return 0.0

        available_internal_kwh = self.soc * self.capacity_kwh
        if available_internal_kwh <= 0:
            return 0.0

        available_output_kwh = available_internal_kwh * self.efficiency
        requested_output_kwh = requested_kw * dt_hours
        actual_output_kwh = min(requested_output_kwh, available_output_kwh)
        actual_internal_kwh = actual_output_kwh / self.efficiency

        self.soc -= actual_internal_kwh / self.capacity_kwh
        self._clamp_soc()

        return actual_output_kwh / dt_hours
