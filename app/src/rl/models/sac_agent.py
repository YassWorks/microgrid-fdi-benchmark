# train with `python -m app.src.rl.models.sac_agent` from the repo root in a CUDA-enabled env

from __future__ import annotations

import importlib.util
import warnings

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.config.component_registry import load_config
from app.src.rl.wrappers.action_smoothing_wrapper import (
    MicrogridActionSmoothingWrapper,
)
from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper
from app.src.utils.component_factory import build_env
from app.src.utils.logger import get_logger
from app.src.utils.model_saver import save_model, save_normalizer
from app.src.utils.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


HAS_TENSORBOARD = importlib.util.find_spec("tensorboard") is not None
if not HAS_TENSORBOARD:
    logger.warning("tensorboard not installed; training will proceed without logging.")


def make_env():
    conf = load_config()
    env = build_env(conf, attacker=None)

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
        policy_kwargs={"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
        tensorboard_log=(
            settings.default_paths["tensorboard"] if HAS_TENSORBOARD else None
        ),
    )

    model.learn(total_timesteps=settings.default_total_timesteps, progress_bar=True)

    import time

    timestamp = time.strftime("%Y%m%d%H%M%S")
    save_model(model, timestamp=timestamp)
    save_normalizer(normalized_env, timestamp=timestamp)
    logger.info("SAC agent training completed and models saved.")


if __name__ == "__main__":
    run()
