from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, type="generation", config=config)
        self.capacity_kw = float(self.config["capacity_kw"])


class BaseSolarGenerationComponent(BaseGenerationComponent):
    pass


class BaseWindGenerationComponent(BaseGenerationComponent):
    pass
