from app.src.env.components.base import BaseComponent


class BaseLoadComponent(BaseComponent):
    """Base class for load components. Implement step(ctx) for power consumption."""

    def __init__(self, name: str, config=None):
        super().__init__(name, type="load", config=config)
        self.is_critical = self.config.get("is_critical", False)
