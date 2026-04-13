import pytest

from app.src.env.components.storage.battery import Battery


def test_charge_clamps_to_power_limit() -> None:
    battery = Battery(
        capacity_kwh=10.0,
        soc=0.5,
        efficiency=0.8,
        max_charge_kw=4.0,
        max_discharge_kw=4.0,
    )

    actual_kw = battery.charge(10.0)

    assert actual_kw == pytest.approx(4.0)
    assert battery.soc == pytest.approx(0.82)


def test_charge_clamps_to_remaining_capacity() -> None:
    battery = Battery(
        capacity_kwh=10.0,
        soc=0.95,
        efficiency=0.8,
        max_charge_kw=4.0,
        max_discharge_kw=4.0,
    )

    actual_kw = battery.charge(4.0)

    assert actual_kw == pytest.approx(0.625)
    assert battery.soc == pytest.approx(1.0)


def test_discharge_clamps_to_available_energy() -> None:
    battery = Battery(
        capacity_kwh=10.0,
        soc=0.1,
        efficiency=0.8,
        max_charge_kw=4.0,
        max_discharge_kw=4.0,
    )

    actual_kw = battery.discharge(4.0)

    assert actual_kw == pytest.approx(0.8)
    assert battery.soc == pytest.approx(0.0)


def test_discharge_clamps_to_power_limit() -> None:
    battery = Battery(
        capacity_kwh=10.0,
        soc=0.9,
        efficiency=0.8,
        max_charge_kw=4.0,
        max_discharge_kw=4.0,
    )

    actual_kw = battery.discharge(10.0)

    assert actual_kw == pytest.approx(4.0)
    assert battery.soc == pytest.approx(0.4)


@pytest.mark.parametrize("method_name", ["charge", "discharge"])
def test_invalid_timestep_raises(method_name: str) -> None:
    battery = Battery()

    with pytest.raises(ValueError, match="dt_hours must be > 0"):
        getattr(battery, method_name)(1.0, dt_hours=0.0)
