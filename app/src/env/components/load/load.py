import numpy as np
from app.src.env.components.load.base import BaseLoadComponent
from app.src.utils.monitoring import Monitoring, monitor_component_step


class LoadComponent(BaseLoadComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, config=config)

    @monitor_component_step("load")
    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx.get("time", 0)
        rng = ctx.get("rng", np.random.default_rng())

        base_kw = 20.0
        evening_peak_kw = 10.0 * np.exp(-((time - 19) ** 2) / 10)
        morning_peak_kw = 5.0 * np.exp(-((time - 8) ** 2) / 10)
        afternoon_peak_kw = 15.0 * np.exp(-((time - 14) ** 2) / 8)
        noise_kw = rng.normal(0, 2)

        demand = max(
            5.0,
            base_kw + evening_peak_kw + morning_peak_kw + afternoon_peak_kw + noise_kw,
        )

        Monitoring.record_load(self.name, demand)

        return {"power": demand}
