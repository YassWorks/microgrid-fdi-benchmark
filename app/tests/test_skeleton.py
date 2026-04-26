import json
import numpy as np

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components


def _convert_to_serializable(obj):
    """Convert numpy arrays and other non-serializable objects to JSON-serializable format."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_to_serializable(i) for i in obj]
    return obj


def test_skeleton():
    conf = load_config()

    comps = build_components(conf)

    system = MicrogridSystem(components=comps, penalties={})
    env = MicrogridEnv(system=system)

    action: dict = {"routing": {}, "setpoints": {}}

    obs = env.reset()

    output = ""

    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(action)
        output += (
            f"Observation:\n{json.dumps(_convert_to_serializable(obs), indent=2)}\n\n"
        )
        output += f"Reward:\n{reward}\n\n"

    # with open("test_output.txt", "w") as f:
    #     f.write(output)
