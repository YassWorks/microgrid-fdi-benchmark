import pytest
from gymnasium.utils.env_checker import check_env

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


@pytest.fixture
def raw_env() -> MicrogridEnv:
    conf = load_config()
    comps = build_components(conf)
    system = MicrogridSystem(components=comps, penalties=conf.get("penalties", {}))
    return MicrogridEnv(system=system)


def test_microgrid_env_passes_gymnasium_check(raw_env):
    """Validate that the bare MicrogridEnv conforms to the Gymnasium API."""
    check_env(raw_env, skip_render_check=True, skip_close_check=True)
