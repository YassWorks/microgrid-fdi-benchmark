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

    system = MicrogridSystem(
        components=comps,
        penalties=conf.get("penalties", {}),
        max_import_kw=float(conf.get("grid", {}).get("max_import_kw", 100.0)),
        max_export_kw=float(conf.get("grid", {}).get("max_export_kw", 100.0)),
    )
    env = MicrogridEnv(system=system)

    obs = env.reset()

    output = ""

    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, _terminated, _truncated, _info = env.step(action)
        output += (
            f"Observation:\n{json.dumps(_convert_to_serializable(obs), indent=2)}\n\n"
        )
        output += f"Reward:\n{reward}\n\n"

    # with open("test_output.txt", "w") as f:
    #     f.write(output)
