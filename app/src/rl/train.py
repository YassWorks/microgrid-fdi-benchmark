import copy
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.attacks.base import BaseAttacker
from app.src.ems.base import BaseEMS
from app.src.factory import build_env
from app.src.rl.envs import AttackEnv, ControlEnv

TRAIN_EPISODE_HOURS = 168
TRAIN_INIT_SOC_RANGE = (0.2, 1.0)

# Validation months are neither training draws with a fixed list nor the test seeds (1000 to 1029).
VALIDATION_SEEDS = range(2000, 2020)

SAC_KWARGS = {
    "learning_rate": 3e-4,
    "buffer_size": 300_000,
    "batch_size": 256,
    "tau": 0.005,
    "learning_starts": 5_000,
    "policy_kwargs": {"net_arch": [256, 256]},
}

# On validation weeks, attackers reached 98 $ per day against the plain MPC at a
# 20% budget with 0.95 and learned slower with 0.99. Controllers did no better
# with 0.95 than with 0.99.
CONTROLLER_GAMMA = 0.99
ATTACKER_GAMMA = 0.95


class Validation(BaseCallback):
    """
    Every ``every`` steps, run the deterministic policy on fixed validation
    weeks and append its mean cost in $ per day to ``<out>_curve.csv``.

    ``cost_sign`` turns the reward into the plant's cost: -1 for a controller,
    +1 for an attacker. With ``keep_best``, the policy with the highest reward
    is written to ``<out>.zip`` with its normalisation statistics.
    """

    def __init__(self, env: gym.Env, out: Path, every: int, cost_sign: int, keep_best):
        super().__init__()
        self.env = env
        self.out = out
        self.every = every
        self.cost_sign = cost_sign
        self.keep_best = keep_best
        self.best = -np.inf

    def _on_training_start(self) -> None:
        with open(f"{self.out}_curve.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timesteps", "validation_cost_per_day"])
        self.next_check = self.model.num_timesteps + self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_check:
            self.next_check += self.every
            self._validate()
        return True

    def _validate(self) -> None:
        normalize = self.model.get_vec_normalize_env().normalize_obs
        rewards = []
        for seed in VALIDATION_SEEDS:
            obs, _ = self.env.reset(seed=seed)
            truncated = False
            while not truncated:
                action, _ = self.model.predict(normalize(obs), deterministic=True)
                obs, reward, _, truncated, _ = self.env.step(action)
                rewards.append(reward)
        mean = float(np.mean(rewards)) * 24
        with open(f"{self.out}_curve.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([self.num_timesteps, self.cost_sign * mean])
        if self.keep_best and mean > self.best:
            self.best = mean
            self.model.save(f"{self.out}.zip")
            self.model.get_vec_normalize_env().save(f"{self.out}_vecnormalize.pkl")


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
    validate_every: int = 10_000,
    validation_attacker: BaseAttacker | None = None,
) -> None:
    """
    Train a SAC controller and save it as ``<out>.zip``, ``<out>_vecnormalize.pkl``
    and ``<out>_replay.pkl``. With ``init``, continue from that saved controller
    (model, normalisation statistics and replay buffer).

    The validation curve is measured under ``validation_attacker``, which must be
    a separate object from ``attacker`` because both keep state within an episode.
    """
    env = ControlEnv(
        build_env(training_config(config), attacker=attacker), relative=True
    )
    check_env = ControlEnv(
        build_env(training_config(config), attacker=validation_attacker)
    )
    check = Validation(check_env, Path(out), validate_every, -1, keep_best=False)
    _train(env, out, timesteps, seed, init, device, check, CONTROLLER_GAMMA)


def train_attacker(
    config: dict,
    victim: BaseEMS,
    epsilon: float,
    out: str | Path,
    timesteps: int,
    seed: int,
    init: str | Path | None = None,
    device: str = "cpu",
    validate_every: int = 10_000,
) -> None:
    """
    Train a SAC attacker with budget ``epsilon`` against a frozen victim. The
    saved policy is the one that did the most damage on the validation weeks.
    With ``init``, start from that saved attacker, for example one trained at a
    larger budget, with an empty replay buffer.
    """
    env = AttackEnv(build_env(training_config(config)), victim, epsilon, relative=True)
    check_env = AttackEnv(build_env(training_config(config)), victim, epsilon)
    check = Validation(check_env, Path(out), validate_every, 1, keep_best=True)
    _train(env, out, timesteps, seed, init, device, check, ATTACKER_GAMMA)


def _train(
    env: gym.Env,
    out: str | Path,
    timesteps: int,
    seed: int,
    init: str | Path | None,
    device: str,
    check: Validation,
    gamma: float,
) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vec_env = DummyVecEnv([lambda: Monitor(env)])

    if init is None:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)
        model = SAC(
            "MlpPolicy",
            vec_env,
            seed=seed,
            device=device,
            verbose=1,
            gamma=gamma,
            **SAC_KWARGS,
        )
    else:
        vec_env = VecNormalize.load(f"{init}_vecnormalize.pkl", vec_env)
        vec_env.training = True
        model = SAC.load(f"{init}.zip", env=vec_env, device=device)
        # A new seed, so that the continuation does not replay the weather it started with.
        model.set_random_seed(seed + model.num_timesteps)
        if check.keep_best:
            # Old transitions belong to another budget, so collect new ones first.
            model.learning_starts = model.num_timesteps + 2_000
        else:
            model.load_replay_buffer(f"{init}_replay.pkl")

    model.learn(
        total_timesteps=timesteps,
        log_interval=20,
        reset_num_timesteps=init is None,
        callback=check,
    )

    if check.best == -np.inf:
        model.save(f"{out}.zip")
        vec_env.save(f"{out}_vecnormalize.pkl")
    if not check.keep_best:
        model.save_replay_buffer(f"{out}_replay.pkl")
