from app.src.env.components.base import BaseComponent


class BaseEMSComponent(BaseComponent):
    def __init__(self, name: str, config=None):
        super().__init__(name, type="ems", config=config)

    def decide(self, observation: dict) -> dict:
        raise NotImplementedError
