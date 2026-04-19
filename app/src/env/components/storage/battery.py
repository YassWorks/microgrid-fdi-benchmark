from app.src.env.components.storage.base import BaseESSComponent


class Battery(BaseESSComponent):
    """Battery model with explicit charge/discharge commands in kW."""

    def __init__(self, name: str, config=None):
        super().__init__(name=name, config=config)

    def charge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        """
        Try to charge the battery and return the actual accepted charge power in kW.
        """
        self._validate_timestep(dt_hours)

        requested_kw = self._clamp_positive(requested_kw, self.max_charge_kw)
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

    def discharge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        """
        Try to discharge the battery and return the actual delivered power in kW.
        """
        self._validate_timestep(dt_hours)

        requested_kw = self._clamp_positive(requested_kw, self.max_discharge_kw)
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

    def step(self, ctx: dict) -> dict:
        """Injectable step interface for MicrogridSystem."""
        action = ctx.get("action", {}).get(self.name, 0.0)
        
        # Positive action = discharge, negative action = charge
        power = 0.0
        if action > 0:
            power = self.discharge(action)
        elif action < 0:
            power = -self.charge(-action)
        
        return {
            "power": power,
            "source": self.name,
            "soc": self.soc,
            "capacity_kwh": self.capacity_kwh,
        }

    def reset(self, ctx: dict):
        """Reset battery state."""
        init_soc = self.config.get("init_soc", 0.5)
        self.soc = float(init_soc)
