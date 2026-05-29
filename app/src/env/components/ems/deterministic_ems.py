from app.src.env.components.ems.base import BaseEMS


class DeterministicEMS(BaseEMS):
    """Operation research based EMS."""

    def __init__(self, component_types: dict[str, str]):
        self.component_types = component_types

    def decide(self, observation: dict) -> dict:
        """Return EMS decisions from the current environment observation."""
        pass
