from app.src.env.components.ems.base import BaseEMSComponent


class DeterministicEMS(BaseEMSComponent):
    def decide(self, observation: dict) -> dict:
        return {
            "routing": {},
            "setpoints": {},
        }
