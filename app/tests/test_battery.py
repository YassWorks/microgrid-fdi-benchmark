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
        }
    )

    actual_kw = battery.charge(10.0)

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
        }
    )

    actual_kw = battery.charge(4.0)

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
        }
    )

    actual_kw = battery.discharge(4.0)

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
        }
    )

    actual_kw = battery.discharge(10.0)

    assert actual_kw == pytest.approx(4.0)
    assert battery.soc == pytest.approx(0.4)


@pytest.mark.parametrize("method_name", ["charge", "discharge"])
def test_invalid_timestep_raises(method_name: str) -> None:
    battery = Battery("battery_1", {})

    with pytest.raises(ValueError, match="dt_hours must be > 0"):
        getattr(battery, method_name)(1.0, dt_hours=0.0)


def test_battery_step_discharge():
    """Test battery step method with discharge action."""
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 100.0,
            "init_soc": 0.5,
            "max_discharge_kw": 20.0,
        }
    )
    
    ctx = {
        "time": 0,
        "rng": None,
        "action": {"battery_1": 10.0},  # Discharge 10 kW
    }
    
    result = battery.step(ctx)
    
    assert "power" in result
    assert result["power"] > 0  # Discharge is positive power
    assert result["source"] == "battery_1"
    assert "soc" in result


def test_battery_step_charge():
    """Test battery step method with charge action."""
    battery = Battery(
        "battery_1",
        {
            "capacity_kwh": 100.0,
            "init_soc": 0.5,
            "max_charge_kw": 20.0,
        }
    )
    
    ctx = {
        "time": 0,
        "rng": None,
        "action": {"battery_1": -10.0},  # Charge 10 kW
    }
    
    result = battery.step(ctx)
    
    assert "power" in result
    assert result["power"] < 0  # Charge is negative power consumption

