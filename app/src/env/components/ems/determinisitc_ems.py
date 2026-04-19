from app.src.env.components.ems.base import BaseEMSComponent


class DeterministicEMS(BaseEMSComponent):
    def __init__(self, name="ems", config=None):
        super().__init__(name, config)

    def step(self, ctx: dict) -> dict:
        """
        Deterministic EMS: no direct power output.
        Returns system state information.
        """
        return {
            "power": 0.0,
            "source": self.name,
            "type": "ems",
        }
