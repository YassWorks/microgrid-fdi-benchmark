from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, type="generation", config=config)
        capacity_kw = self.config["capacity_kw"]

        if capacity_kw <= 0:
            raise ValueError("capacity_kw must be > 0")

        self.capacity_kw = float(capacity_kw)


class BaseSolarGenerationComponent(BaseGenerationComponent):
    pass


class BaseWindGenerationComponent(BaseGenerationComponent):
    pass
