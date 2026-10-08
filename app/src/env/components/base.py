from typing import ClassVar


class BaseComponent:

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {"power": (0, 1e4)}

    def __init__(self, name: str, type: str, config: dict | None = None):
        self.name = name
        self.type = type
        self.config = config or {}

    def reset(self, ctx: dict):
        # stateless components can use the default reset
        return None

    def step(self, ctx: dict, setpoints: dict) -> dict:
        raise NotImplementedError
