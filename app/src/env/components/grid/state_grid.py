from app.src.env.components.grid.base import BaseMainGridComponent


class MockStateGrid(BaseMainGridComponent):
    def __init__(self):
        super().__init__()

    def grid_generate(self, need):
        """Stable grid that always meets the demand. In kW."""
        return need

    def grid_sink(self, power):
        """Stable grid that can always absorb excess power. In kW."""
        return


class StateGrid(BaseMainGridComponent):
    def __init__(self):
        super().__init__()
