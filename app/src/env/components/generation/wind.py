import numpy as np
from app.src.env.components.generation.base import BaseWindGenerationComponent
from app.src.utils.monitoring import Monitoring, monitor_component_step


class WindProduction(BaseWindGenerationComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    @monitor_component_step("wind")
    def step(self, ctx: dict, setpoints: dict) -> dict:
        weather = ctx.get("weather", {})
        wind_speed = weather.get("wind_speed", 0.0)

        base_power = self.capacity_kw * np.clip((wind_speed / 12) ** 3, 0, 1)

        intensity = setpoints.get("generation_intensity", 1.0)
        intensity = float(np.clip(intensity, 0.0, 1.0))
        power = base_power * intensity

        Monitoring.record_generation(self.name, power)

        return {"power": power}
