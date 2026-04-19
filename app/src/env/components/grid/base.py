from app.src.env.components.base import BaseComponent


class BaseMainGridComponent(BaseComponent):
    def __init__(self, name: str, config=None):
        super().__init__(name, type="grid", config=config)
