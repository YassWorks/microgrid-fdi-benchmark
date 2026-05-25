from app.src.env.components.base import BaseComponent


class BaseLoadComponent(BaseComponent):

    def __init__(self, name: str, config=None):
        super().__init__(name, type="load", config=config)
