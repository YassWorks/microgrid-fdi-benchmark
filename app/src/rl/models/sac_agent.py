"""Train the SAC policy used by the microgrid EMS."""

from __future__ import annotations

import os

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.env_checker import check_env

import torch

from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import (
    build_attacker,
    build_components,
    build_penalties,
)
from app.src.utils.model_saver import save_model, save_normalizer
from app.src.utils.settings import get_settings
from app.src.utils.logger import get_logger

from app.src.rl.wrappers.action_smoothing_wrapper import (
    MicrogridActionSmoothingWrapper,
)
from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper

logger = get_logger(__name__)
settings = get_settings()

DEFAULT_TOTAL_TIMESTEPS = int(os.getenv("SAC_TOTAL_TIMESTEPS", "100000"))
DEFAULT_SMOOTHING_ALPHA = float(os.getenv("SAC_ACTION_SMOOTHING_ALPHA", "0.7"))

try:
    import tensorboard

    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    logger.warning("tensorboard not installed; training will proceed without logging.")

def _resolve_bc_pretrain_path(conf: dict) -> str | None:
    path = conf.get("trainer", {}).get("config", {}).get("bc_pretrain_path")
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.abspath(path)

def make_env():
    conf = load_config()
    comps = build_components(conf)
    penalties = build_penalties(conf)
    attacker = build_attacker(conf)

    grid = conf.get("grid", {})
    system = MicrogridSystem(
        components=comps,
        penalties=penalties,
        max_import_kw=float(grid.get("max_import_kw", 100.0)),
        max_export_kw=float(grid.get("max_export_kw", 100.0)),
        attacker=attacker,
    )
    env = MicrogridEnv(system=system)

    env = MicrogridActionWrapper(env)
    env = MicrogridActionSmoothingWrapper(env, smoothing_alpha=DEFAULT_SMOOTHING_ALPHA)
    env = MicrogridObsWrapper(env)

    return env


def run():
    logger.info("SAC agent training started.")
    conf = load_config()
    env = DummyVecEnv([make_env])

    check_env(env.envs[0])

    normalized_env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
    )

    model = SAC(
        "MlpPolicy",
        normalized_env,
        device="cuda",
        verbose=1,
        learning_rate=1e-4,
        learning_starts=5_000,
        buffer_size=500_000,
        batch_size=128,
        gamma=0.995,
        tau=0.01,
        ent_coef="auto",
        use_sde=True,
        use_sde_at_warmup=True,
        policy_kwargs={"net_arch": dict(pi=[256, 256], qf=[256, 256])},
        tensorboard_log=(
            settings.default_paths["tensorboard"] if HAS_TENSORBOARD else None
        ),
    )

    # Attempt to warm-start from BC model if path is provided and file exists.
    bc_path = _resolve_bc_pretrain_path(conf)
    if bc_path and os.path.exists(bc_path):
        try:
            bc_state = torch.load(bc_path, map_location="cpu")
            policy_state = model.policy.state_dict()

            used_bc_keys = set()
            replaced = 0

            # For each parameter in the SB3 policy, try to find a BC tensor with the same shape.
            for pk, pv in list(policy_state.items()):
                for bk, bv in bc_state.items():
                    if bk in used_bc_keys:
                        continue
                    if tuple(bv.shape) == tuple(pv.shape):
                        policy_state[pk] = bv.clone()
                        used_bc_keys.add(bk)
                        replaced += 1
                        break

            model.policy.load_state_dict(policy_state, strict=False)
            logger.info(
                f"Warm-started SAC policy from BC model '{bc_path}': {replaced} tensors copied."
            )
        except Exception as exc:
            logger.warning(f"Failed to warm-start from BC model '{bc_path}': {exc}")


    model.learn(total_timesteps=DEFAULT_TOTAL_TIMESTEPS, progress_bar=True)

    save_model(model)
    save_normalizer(normalized_env)
    logger.info("SAC agent training completed and models saved.")


if __name__ == "__main__":
    run()
