class BaseComponent:
    def __init__(self, name: str, type: str, config: dict | None = None):
        self.name = name
        self.type = type
        self.config = config or {}

    def reset(self, ctx: dict):
        pass

    def step(self, ctx: dict) -> dict:
        raise NotImplementedError

    def get_state(self) -> dict:
        return {}