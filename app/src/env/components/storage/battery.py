import numpy as np
from app.src.env.components.storage.base import BaseESSComponent


class MockBattery(BaseESSComponent):
    """
    Realistic battery model for energy storage in a microgrid environment.
    The battery has a defined capacity, state of charge (SOC), and efficiency.
    The SOC is updated based on charging and discharging actions, with efficiency losses accounted for.

    Attributes:
        - capacity_kwh (kWh): The maximum energy the battery can store.
        - soc (0-1): The current state of charge of the battery as a percentage (0.0 to 1.0).
        - efficiency (0-1): The round-trip efficiency of the battery.
        - max_charge_kw (kW): The maximum charging power the battery can handle.
        - max_discharge_kw (kW): The maximum discharging power the battery can handle.
    """

    def __init__(
        self,
        capacity_kwh: float = 100.0,
        soc: float = 0.5,
        efficiency: float = 0.95,
        max_charge_kw: float = 20.0,
        max_discharge_kw: float = 20.0,
    ):
        self.capacity_kwh = capacity_kwh
        self.soc = soc
        self.efficiency = efficiency
        self.max_charge_kw = max_charge_kw
        self.max_discharge_kw = max_discharge_kw

    def step(self, action: float, dt_hours: float) -> float:
        """
        action ∈ [-1,1]
        Positive action represents charging the battery (+kW),
        Negative action represents discharging the battery (-kW).

        Returns actual power exchanged in kW.
        """
        action = np.clip(action, -1.0, 1.0)

        power_kw = action

        if action >= 0:  # charging
            self.battery_store(dt_hours)
            power_kw *= self.max_charge_kw

        else:  # discharging
            self.battery_release(dt_hours)
            power_kw *= self.max_discharge_kw

        self.soc = np.clip(self.soc, 0.0, 1.0)
        
        return power_kw

    def battery_store(self, dt_hours: float):
        """Charge the battery, accounting for efficiency losses."""
        energy_in_kwh = self.max_charge_kw * dt_hours * self.efficiency
        self.soc += energy_in_kwh / self.capacity_kwh

    def battery_release(self, dt_hours: float):
        """Discharge the battery, accounting for efficiency losses."""
        energy_out_kwh = (self.max_discharge_kw * dt_hours) / self.efficiency
        self.soc += energy_out_kwh / self.capacity_kwh


class Battery(BaseESSComponent):
    def __init__(self):
        super().__init__()
