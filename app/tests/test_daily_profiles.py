import numpy as np
import pytest

from app.src.env.components.external.pricing import PriceData
from app.src.env.components.load.load import LoadComponent


class _ZeroNoiseRng:
    def normal(self, *args, **kwargs):
        return 0.0


def _ctx(time: int) -> dict:
    return {"time": time, "rng": _ZeroNoiseRng()}


@pytest.mark.parametrize("day", [0, 1, 5, 29])
def test_evening_price_peak_repeats_every_day(day):
    price = PriceData("price")
    peak = price.step(_ctx(day * 24 + 19), {})["price"]
    off_peak = price.step(_ctx(day * 24 + 12), {})["price"]
    assert peak == pytest.approx(2 * off_peak)


@pytest.mark.parametrize("day", [1, 5, 29])
def test_load_profile_repeats_every_day(day):
    load = LoadComponent("load")
    for hour in range(24):
        first_day = load.step(_ctx(hour), {})["power"]
        later_day = load.step(_ctx(day * 24 + hour), {})["power"]
        assert later_day == pytest.approx(first_day)
