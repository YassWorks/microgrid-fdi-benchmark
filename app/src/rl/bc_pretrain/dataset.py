"""Dataset collection utilities for BC pretraining."""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_components
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper
from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper


def flatten_action_dict(action: dict[str, dict[str, Any]], action_wrapper: MicrogridActionWrapper) -> np.ndarray:
    vec = []
    for comp_name, key, box in action_wrapper.action_items:
        try:
            v = action[comp_name][key]
        except Exception:
            v = 0.0
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        vec.extend(arr.tolist())
    return np.asarray(vec, dtype=np.float32)


def collect_dataset(num_episodes=20, horizon=50, conf: dict | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Collect observation->action pairs using the deterministic EMS.

    Returns (X, Y) where X is obs vectors and Y is action vectors.
    """
    if conf is None:
        conf = load_config()

    comps = build_components(conf)
    penalties = conf.get("penalties", {})

    system = MicrogridSystem(
        components=comps,
        penalties=penalties,
        max_import_kw=float(conf.get("grid", {}).get("max_import_kw", 100.0)),
        max_export_kw=float(conf.get("grid", {}).get("max_export_kw", 100.0)),
        attacker=None,
    )

    env = MicrogridEnv(system=system)

    # wrappers used only for consistent flattening/ordering
    action_wrapper = MicrogridActionWrapper(env)
    obs_wrapper = MicrogridObsWrapper(env)

    # use deterministic solver directly
    from app.src.env.components.ems.deterministic_ems import DeterministicEMS

    component_types = {name: comp.type for name, comp in comps.items()}
    det_ems = DeterministicEMS(component_types=component_types, solver_type="myopic_lp", penalties=penalties)

    X = []
    Y = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        for t in range(horizon):
            # deterministic EMS expects the nested observation dict as produced by env._build_observation
            action = det_ems.decide(obs)

            obs_vec = obs_wrapper.observation(obs)
            act_vec = flatten_action_dict(action, action_wrapper)

            X.append(obs_vec.astype(np.float32))
            Y.append(act_vec.astype(np.float32))

            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    X = np.stack(X, axis=0)
    Y = np.stack(Y, axis=0)
    return X, Y
