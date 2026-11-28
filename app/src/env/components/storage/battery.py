from app.src.env.components.storage.base import BaseESSComponent


class Battery(BaseESSComponent):
    """
    Battery Energy Storage System (BESS).

    The EMS sends a single signed setpoint ``p_set``:
        * p_set > 0  -> discharge (source)
        * p_set < 0  -> charge    (sink)
        * p_set = 0  -> idle

    Physical limits are enforced internally:
        * Charge  capped by ``max_charge_kw`` and remaining SOC headroom.
        * Discharge capped by ``max_discharge_kw`` and current SOC.
    """

    def __init__(self, name: str, config=None):
        super().__init__(name=name, config=config)

    def reset(self, ctx: dict) -> None:
        soc_range = self.config.get("init_soc_range")
        if soc_range is None:
            self.soc = float(self.config["init_soc"])
        else:
            self.soc = float(ctx["rng"].uniform(*soc_range))

    def observe(self, ctx: dict) -> dict:
        return {"soc": self.soc}

    def step(self, ctx: dict, setpoints: dict) -> dict:
        p_set = float(setpoints["p_set"])
        dt_hours = float(ctx["dt_hours"])

        if p_set > 0:
            actual_discharge = self.apply_discharge(p_set, dt_hours)
            actual_charge = 0.0
        elif p_set < 0:
            actual_charge = self.apply_charge(-p_set, dt_hours)
            actual_discharge = 0.0
        else:
            actual_charge = actual_discharge = 0.0

        net_power = actual_discharge - actual_charge

        return {
            "power": net_power,
            "soc": self.soc,
        }

    def apply_charge(self, requested_kw: float, dt_hours: float = 1.0) -> float:
        requested_kw = min(max(float(requested_kw), 0.0), self.max_charge_kw)
        if requested_kw == 0:
            return 0.0

        available_room_kwh = (self.full_soc_threshold - self.soc) * self.capacity_kwh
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

        available_internal_kwh = (
            max(0.0, (self.soc - self.min_discharge_soc)) * self.capacity_kwh
        )
        if available_internal_kwh <= 0:
            return 0.0

        available_output_kwh = available_internal_kwh * self.efficiency
        requested_output_kwh = requested_kw * dt_hours
        actual_output_kwh = min(requested_output_kwh, available_output_kwh)
        actual_internal_kwh = actual_output_kwh / self.efficiency

        self.soc -= actual_internal_kwh / self.capacity_kwh
        self._clamp_soc()

        return actual_output_kwh / dt_hours
