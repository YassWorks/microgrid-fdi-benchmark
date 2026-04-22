import pytest

from app.src.env.components.storage.battery import Battery


def test_charge_clamps_to_power_limit() -> None:
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 10.0,
            "init_soc": 0.5,
            "efficiency": 0.8,
            "max_charge_kw": 4.0,
            "max_discharge_kw": 4.0,
        },
    )

    actual_kw = battery.apply_charge(10.0)

    assert actual_kw == pytest.approx(4.0)
    assert battery.soc == pytest.approx(0.82)


def test_charge_clamps_to_remaining_capacity() -> None:
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 10.0,
            "init_soc": 0.95,
            "efficiency": 0.8,
            "max_charge_kw": 4.0,
            "max_discharge_kw": 4.0,
        },
    )

    actual_kw = battery.apply_charge(4.0)

    assert actual_kw == pytest.approx(0.625)
    assert battery.soc == pytest.approx(1.0)


def test_discharge_clamps_to_available_energy() -> None:
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 10.0,
            "init_soc": 0.1,
            "efficiency": 0.8,
            "max_charge_kw": 4.0,
            "max_discharge_kw": 4.0,
        },
    )

    actual_kw = battery.apply_discharge(4.0)

    assert actual_kw == pytest.approx(0.8)
    assert battery.soc == pytest.approx(0.0)


def test_discharge_clamps_to_power_limit() -> None:
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 10.0,
            "init_soc": 0.9,
            "efficiency": 0.8,
            "max_charge_kw": 4.0,
            "max_discharge_kw": 4.0,
        },
    )

    actual_kw = battery.apply_discharge(10.0)

    assert actual_kw == pytest.approx(4.0)
    assert battery.soc == pytest.approx(0.4)


def test_battery_step() -> None:
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 100.0,
            "init_soc": 0.5,
            "max_discharge_kw": 20.0,
        },
    )

    result = battery.step({}, {})

    assert "charge_power" in result
    assert "discharge_power" in result
    assert "soc" in result
    assert result["soc"] == 0.5
