import copy
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.attacks.base import BaseAttacker
from app.src.ems.base import BaseEMS
from app.src.factory import build_env
from app.src.rl.envs import AttackEnv, ControlEnv

TRAIN_EPISODE_HOURS = 168
TRAIN_INIT_SOC_RANGE = (0.2, 1.0)

SAC_KWARGS = {
    "learning_rate": 3e-4,
    "buffer_size": 300_000,
    "batch_size": 256,
    "gamma": 0.99,
    "tau": 0.005,
    "learning_starts": 5_000,
    "policy_kwargs": {"net_arch": [256, 256]},
}


def training_config(config: dict) -> dict:
    """Copy of the config with one-week episodes and a random initial charge in every battery."""
    config = copy.deepcopy(config)
    config["episode_horizon"] = TRAIN_EPISODE_HOURS
    for spec in config["components"].values():
        if spec["type"] == "battery":
            spec["config"]["init_soc_range"] = list(TRAIN_INIT_SOC_RANGE)
    return config


def train_controller(
    config: dict,
    out: str | Path,
    timesteps: int,
    seed: int,
    attacker: BaseAttacker | None = None,
    init: str | Path | None = None,
    device: str = "cpu",
) -> None:
    """
    Train a SAC controller and save it as ``<out>.zip``, ``<out>_vecnormalize.pkl``
    and ``<out>_replay.pkl``. With ``init``, continue from that saved controller
    (model, normalisation statistics and replay buffer).
    """
    env = ControlEnv(build_env(training_config(config), attacker=attacker))
    _train(env, out, timesteps, seed, init, device)


def train_attacker(
    config: dict,
    victim: BaseEMS,
    epsilon: float,
    out: str | Path,
    timesteps: int,
    seed: int,
    device: str = "cpu",
) -> None:
    """Train a SAC attacker with budget ``epsilon`` against a frozen victim and save it under ``out``."""
    env = AttackEnv(build_env(training_config(config)), victim, epsilon)
    _train(env, out, timesteps, seed, None, device)


def _train(
    env: gym.Env,
    out: str | Path,
    timesteps: int,
    seed: int,
    init: str | Path | None,
    device: str,
) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vec_env = DummyVecEnv([lambda: Monitor(env)])

    if init is None:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)
        model = SAC(
            "MlpPolicy", vec_env, seed=seed, device=device, verbose=1, **SAC_KWARGS
        )
    else:
        vec_env = VecNormalize.load(f"{init}_vecnormalize.pkl", vec_env)
        vec_env.training = True
        model = SAC.load(f"{init}.zip", env=vec_env, device=device)
        model.set_random_seed(seed)
        model.load_replay_buffer(f"{init}_replay.pkl")

    model.learn(
        total_timesteps=timesteps, log_interval=20, reset_num_timesteps=init is None
    )

    model.save(f"{out}.zip")
    vec_env.save(f"{out}_vecnormalize.pkl")
    model.save_replay_buffer(f"{out}_replay.pkl")
