from app.src.env.components.generation.base import BaseGenerationComponent


class MockCHPProduction(BaseGenerationComponent):
    def __init__(self):
        super().__init__()

    def chp_generate(self, action: float, capacity_kw: float) -> float:
        """
        CHP : Combined Heat and Power production depends on the control action and the capacity of the CHP unit.
            Generate synthetic CHP output based on the control action and CHP capacity.
            The output is directly proportional to the control action, which represents the level of operation of the CHP unit.
        CHP is controllable thermal generator.

        Returns: Power output in kW
        """
        return (action * capacity_kw) if self.on else 0.0


class CHPProduction(BaseGenerationComponent):
    def __init__(self):
        super().__init__()
