from app.src.env.components.ems.base import BaseEMS


class DeterministicEMS(BaseEMS):
    """Rule-based EMS that computes routing and component setpoints."""

    def __init__(self, component_types: dict[str, str]):
        self.component_types = component_types

    def decide(self, observation: dict) -> dict:
        """Return EMS decisions from the current environment observation."""
        setpoints = self._compute_setpoints(observation)
        routing = self._build_routing(observation)
        return {"routing": routing, "setpoints": setpoints}

    def _compute_setpoints(self, state: dict) -> dict[str, dict]:
        """Build generation and storage setpoints from parsed state."""
        pass

    def _build_routing(self, state: dict) -> dict:
        """Create routing weights between energy sources and sinks."""
        pass
