import numpy as np
import pytest

from app.src.env.components.base import AR1
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.generation.wind import WindProduction
from app.src.env.components.load.load import LoadComponent
from app.src.env.components.storage.battery import Battery

BATTERY = {
    "capacity_kwh": 100,
    "init_soc": 0.5,
    "max_charge_kw": 50,
    "max_discharge_kw": 50,
    "efficiency": 0.9,
    "full_soc_threshold": 1.0,
    "min_discharge_soc": 0.2,
}


def _ctx(time=0, seed=0):
    return {"time": time, "rng": np.random.default_rng(seed), "dt_hours": 1.0}


def test_ar1_keeps_its_stationary_spread():
    process = AR1(rho=0.9, sigma=2.0)
    rng = np.random.default_rng(0)
    process.reset(rng)
    samples = []
    for _ in range(20_000):
        process.advance(rng)
        samples.append(process.x)
    assert np.std(samples) == pytest.approx(2.0, rel=0.1)
    assert np.corrcoef(samples[:-1], samples[1:])[0, 1] == pytest.approx(0.9, abs=0.02)


def test_load_profile_repeats_every_24_hours():
    load = LoadComponent("load")
    assert load.profile(5) == pytest.approx(load.profile(29))
    assert load.profile(19) > load.profile(3)


def test_load_reading_matches_what_is_dispatched():
    load = LoadComponent("load")
    ctx = _ctx(time=7)
    load.reset(ctx)
    assert load.observe(ctx)["power"] == load.step(ctx, {})["power"]


def test_load_forecast_starts_at_reading_and_returns_to_profile():
    load = LoadComponent("load")
    reading = 1.3 * load.profile(10)
    forecast = load.forecast(reading, time=10, horizon=48)
    assert forecast[0] == pytest.approx(reading)
    assert forecast[-1] == pytest.approx(load.profile(10 + 47), rel=0.01)


def test_price_forecast_starts_at_reading_and_follows_tariff():
    price = PriceData("price")
    forecast = price.forecast(reading=0.25, time=17, horizon=24)
    assert forecast[0] == pytest.approx(0.25)
    assert forecast[1] > 0.35  # 18:00 is on-peak


def test_weather_stays_in_range():
    weather = WeatherData("weather")
    ctx = _ctx()
    weather.reset(ctx)
    for _ in range(500):
        weather.advance(ctx)
        reading = weather.observe(ctx)
        assert 0.0 <= reading["cloud_cover"] <= 1.0
        assert 0.0 <= reading["wind_speed"] <= 20.0


def test_solar_is_zero_at_night_and_cut_by_clouds():
    solar = SolarProduction("solar", {"capacity_kw": 100})
    assert solar.available(2, {"cloud_cover": 0.0}) == 0.0
    assert solar.available(12, {"cloud_cover": 0.0}) == pytest.approx(100.0)
    assert solar.available(12, {"cloud_cover": 0.4}) == pytest.approx(60.0)


def test_wind_power_curve_saturates_at_rated_speed():
    wind = WindProduction("wind", {"capacity_kw": 60})
    assert wind.available(0, {"wind_speed": 6.0}) == pytest.approx(60 * 0.125)
    assert wind.available(0, {"wind_speed": 15.0}) == pytest.approx(60.0)


def test_generation_setpoint_scales_available_power():
    solar = SolarProduction("solar", {"capacity_kw": 100})
    ctx = {"time": 12, "weather": {"cloud_cover": 0.0}}
    result = solar.step(ctx, {"intensity": 0.25})
    assert result["power"] == pytest.approx(25.0)
    assert result["available_power"] == pytest.approx(100.0)


def test_battery_charge_stores_less_than_it_draws():
    battery = Battery("battery", dict(BATTERY))
    battery.reset(_ctx())
    result = battery.step(_ctx(), {"p_set": -20.0})
    assert result["power"] == pytest.approx(-20.0)
    assert battery.soc == pytest.approx(0.5 + 20.0 * 0.9 / 100)


def test_battery_discharge_stops_at_the_floor():
    battery = Battery("battery", dict(BATTERY))
    battery.reset(_ctx())
    delivered = sum(battery.step(_ctx(), {"p_set": 50.0})["power"] for _ in range(3))
    assert battery.soc == pytest.approx(0.2)
    assert delivered == pytest.approx((0.5 - 0.2) * 100 * 0.9)


def test_battery_charge_stops_when_full():
    battery = Battery("battery", dict(BATTERY))
    battery.reset(_ctx())
    for _ in range(5):
        battery.step(_ctx(), {"p_set": -50.0})
    assert battery.soc == pytest.approx(1.0)
    assert battery.step(_ctx(), {"p_set": -50.0})["power"] == 0.0


def test_battery_random_initial_charge_is_opt_in():
    battery = Battery("battery", {**BATTERY, "init_soc_range": [0.3, 0.9]})
    battery.reset(_ctx(seed=3))
    assert 0.3 <= battery.soc <= 0.9
    assert battery.soc != 0.5
