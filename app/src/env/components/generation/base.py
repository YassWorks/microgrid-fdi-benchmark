from app.src.env.components.base import BaseComponent


class BaseGenerationComponent(BaseComponent):
    def __init__(self):
        super().__init__()
        self.on: bool = True

    def toggle(self):
        self.on = not self.on

    def enable(self):
        self.on = True

    def disable(self):
        self.on = False
