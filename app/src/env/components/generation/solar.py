import numpy as np
from app.src.env.components.generation.base import BaseSolarGenerationComponent
from app.src.utils.monitoring import Monitoring, monitor_component_step


class SolarProduction(BaseSolarGenerationComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, config)

    @monitor_component_step("solar")
    def step(self, ctx: dict, setpoints: dict) -> dict:
        time = ctx.get("time", 0)
        weather = ctx.get("weather", {})
        cloud = weather.get("cloud_cover", 0.0)

        daylight = max(0, np.sin((time - 6) / 12 * np.pi))
        base_power = self.capacity_kw * daylight * (1 - cloud)

        intensity = setpoints.get("generation_intensity", 1.0)
        intensity = float(np.clip(intensity, 0.0, 1.0))
        power = base_power * intensity

        Monitoring.record_generation(self.name, power)

        return {"power": power}
