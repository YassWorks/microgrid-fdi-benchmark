from app.src.config.component_registery import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


def test_skeleton():
    conf = load_config()

    comps = build_components(conf)

    system = MicrogridSystem(components=comps, penalties={})
    env = MicrogridEnv(system=system)

    action: dict = {"routing": {}, "setpoints": {}}

    obs = env.reset()

    obs, reward, terminated, truncated, info = env.step(action)

    print(obs)

    print(reward)
    assert 1 == 1
