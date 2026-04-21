from app.src.utils.logger import get_logger


logger = get_logger(__name__)


class MicrogridSystem:
    """
    A composite system that contains multiple components and an optional attacker.
    """

    def __init__(self, components: dict, attacker=None):
        self.components = components
        self.attacker = attacker

    def reset(self, ctx):
        for comp in self.components.values():
            comp.reset(ctx)

    def step(self, ctx):
        results = {}

        # 1. components step
        for name, comp in self.components.items():
            results[name] = comp.step(ctx)

        # 2. attackers injection
        if self.attacker:
            results = self.attacker.attack(results, self.components, ctx)

        # 3. flows
        flows = self._compute_flows(results)

        # 4. global metrics
        total_gen = sum(v["power"] for v in results.values() if v.get("power", 0) > 0)
        total_load = sum(-v["power"] for v in results.values() if v.get("power", 0) < 0)
        supply_demand_gap = total_gen - total_load

        return {
            "results": results,
            "flows": flows,
            "total_generation": total_gen,
            "total_load": total_load,
            "supply_demand_gap": supply_demand_gap,
        }

    def _compute_flows(self, results):
        flows = []

        producers = {k: v["power"] for k, v in results.items() if v.get("power", 0) > 0}
        consumers = {
            k: -v["power"] for k, v in results.items() if v.get("power", 0) < 0
        }

        for p in list(producers.keys()):
            for c in list(consumers.keys()):
                flow = min(producers[p], consumers[c])
                if flow > 0:
                    flows.append({"from": p, "to": c, "power": flow})
                    producers[p] -= flow
                    consumers[c] -= flow

        logger.debug(f"Computed flows: {flows}")
        return flows
