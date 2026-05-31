# use `uv run -m app.src.rl.models.sac_agent` in root dir to get the models

from __future__ import annotations

import warnings

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.env_checker import check_env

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


try:
    import tensorboard

    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    logger.warning("tensorboard not installed; training will proceed without logging.")


def make_env():
    conf = load_config()
    comps = build_components(conf)
    penalties = build_penalties(conf)
    attacker = build_attacker(conf)

    grid = conf.get("grid", {})
    system = MicrogridSystem(
        components=comps,
        penalties=penalties,
        max_import_kw=float(grid["max_import_kw"]),
        max_export_kw=float(grid["max_export_kw"]),
        attacker=attacker,
    )
    env = MicrogridEnv(system=system)

    env = MicrogridActionWrapper(env)
    env = MicrogridActionSmoothingWrapper(
        env, smoothing_alpha=settings.default_smoothing_alpha
    )
    env = MicrogridObsWrapper(env)

    return env


def run():
    logger.info("SAC agent training started.")
    env = DummyVecEnv([make_env])

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"We recommend you to use a symmetric and normalized Box action space",
            category=UserWarning,
            module=r"stable_baselines3\.common\.env_checker",
        )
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
        verbose=0,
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

    model.learn(total_timesteps=settings.default_total_timesteps, progress_bar=True)

    save_model(model)
    save_normalizer(normalized_env)
    logger.info("SAC agent training completed and models saved.")


if __name__ == "__main__":
    run()
