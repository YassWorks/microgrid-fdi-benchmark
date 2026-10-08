from typing import ClassVar

from app.src.env.composite.microgrid_system import MicrogridSystem


class _Stub:
    def __init__(self, type_, result):
        self.type = type_
        self._result = result

    def reset(self, ctx):
        pass

    def step(self, ctx, setpoints):
        return dict(self._result)


class _Battery(_Stub):
    min_discharge_soc = 0.2
    full_soc_threshold = 1.0
    capacity_kwh = 100.0
    max_charge_kw = 100.0
    max_discharge_kw = 200.0
    efficiency = 1.0
    config: ClassVar[dict] = {"full_soc_threshold": 1.0, "min_discharge_soc": 0.2}


PENALTIES = {
    "curtailment_penalty_per_kwh": 0.1,
    "curtailment_price_reference": 0.2,
    "curtailment_price_sensitivity": 0.0,
    "battery_degradation_penalty_per_kwh": 0.0,
    "grid_exchange_penalty_per_kwh": 0.0,
    "blackout_penalty_per_kwh": 1.0,
    "action_variation_penalty_per_unit": 0.0,
}


def _system(gen_kw: float, load_kw: float, batt_kw: float) -> MicrogridSystem:
    comps = {
        "solar": _Stub("generation", {"power": gen_kw, "available_power": gen_kw}),
        "load": _Stub("load", {"power": load_kw}),
        "batt": _Battery("storage", {"power": batt_kw, "soc": 0.5}),
        "price": _Stub("external", {"price": 0.2}),
    }
    return MicrogridSystem(
        comps, PENALTIES, max_import_kw=100.0, max_export_kw=100.0
    )


def _action():
    return {
        "solar": {"intensity": 1.0},
        "batt": {"p_set": 0.0},
        "grid": {"p_set": -100.0},
    }


def test_curtailment_never_exceeds_generation():
    # Night: no generation, battery dumps 200 kW into a 40 kW load while
    # the grid is already exporting at its 100 kW limit -> 60 kW surplus.
    out = _system(gen_kw=0.0, load_kw=40.0, batt_kw=200.0).step({"time": 0}, _action())

    assert out["generation"] >= 0.0
    assert out["curtailed_kwh"] <= 0.0 + 1e-9
