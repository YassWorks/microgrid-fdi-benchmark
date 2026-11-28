import copy

import pytest

from app.src.factory import load_config


@pytest.fixture
def config() -> dict:
    """The repo config with two-day episodes, so tests stay fast."""
    config = copy.deepcopy(load_config())
    config["episode_horizon"] = 48
    return config
