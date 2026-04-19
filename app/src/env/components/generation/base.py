from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent):
    def __init__(self, name: str, config=None):
        super().__init__(name, type="generation", config=config)
        self.on = True
        self.capacity_kw = self.config.get("capacity_kw", 0)

    def toggle(self):
        self.on = not self.on

    def enable(self):
        self.on = True

    def disable(self):
        self.on = False


class BaseSolarGenerationComponent(BaseGenerationComponent):
    """Base class for solar generation components. Implement step(ctx) for power output."""

    pass


class BaseWindGenerationComponent(BaseGenerationComponent):
    """Base class for wind generation components. Implement step(ctx) for power output."""

    pass


class BaseCHPGenerationComponent(BaseGenerationComponent):
    """Base class for CHP generation components. Implement step(ctx) for power output."""

    pass
