import numpy as np
from app.src.env.components.storage.base import BaseESSComponent


class MockBattery(BaseESSComponent):
    """
    Realistic battery model for energy storage in a microgrid environment.
    The battery has a defined capacity, state of charge (SOC), and efficiency.
    The SOC is updated based on charging and discharging actions, with efficiency losses accounted for.
    Attributes:
        - capacity (kWh): The maximum energy the battery can store.
        - soc (kWh): The current state of charge of the battery.
        - efficiency (0-1): The round-trip efficiency of the battery, representing energy losses during charging and discharging.
        - max_charge (kW): The maximum charging power the battery can handle.
        - max_discharge (kW): The maximum discharging power the battery can handle.
    """

    def __init__(
        self,
        capacity: float = 100.0,
        soc: float = 0.5,
        efficiency: float = 0.95,
        max_charge: float = 20.0,
        max_discharge: float = 20.0,
    ):
        self.capacity = capacity
        self.soc = soc
        self.efficiency = efficiency
        self.max_charge = max_charge
        self.max_discharge = max_discharge

    def step(self, action: float):
        """
        action ∈ [-1,1]
        if action positive, it represents charging the battery, while a negative action represents discharging.
        """
        if action > 0:
            power = action * self.max_discharge
            energy = power / self.efficiency
            self.soc -= energy / self.capacity
        else:
            power = action * self.max_charge
            energy = power * self.efficiency
            self.soc -= energy / self.capacity

        self.soc = np.clip(self.soc, 0, self.capacity)

        return power


class Battery(BaseESSComponent):
    def __init__(self):
        super().__init__()
