from app.src.env.components.base import BaseComponent


class BaseLoadComponent(BaseComponent):
    def __init__(self, is_critical: bool = False):
        super().__init__()
        self.is_critical = is_critical
