from app.src.env.components.grid.base import BaseMainGridComponent


class StateGrid(BaseMainGridComponent):
    def __init__(self, name="grid", config=None):
        super().__init__(name, config)
        self.max_import_kw = self.config.get("max_import_kw", 1000.0)
        self.max_export_kw = self.config.get("max_export_kw", 1000.0)

    def grid_generate(self, need):
        """Stable grid that always meets the demand. In kW."""
        return min(need, self.max_import_kw)

    def grid_sink(self, power):
        """Stable grid that can always absorb excess power. In kW."""
        return min(power, self.max_export_kw)

    def step(self, ctx: dict) -> dict:
        """
        Injectable step interface for MicrogridSystem.
        Grid does not generate/consume directly - it provides interconnection.
        """
        return {
            "power": 0.0,  # Grid is passive in this context
            "source": self.name,
            "type": "grid_connection",
        }
