# launch using `uv run -m app.src.attacks.train.alternating_loop` from the root dir to get all the models

from __future__ import annotations

import warnings
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from app.src.attacks.rl_attacker import RLAttacker
from app.src.attacks.train.adversarial_wrapper import AdversarialAttackWrapper
from app.src.config.component_registry import load_config
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.ems.rl_ems import RLEMS
from app.src.env.microgrid import MicrogridEnv
from app.src.rl.wrappers.action_smoothing_wrapper import (
    MicrogridActionSmoothingWrapper,
)
from app.src.rl.wrappers.action_wrapper import MicrogridActionWrapper
from app.src.rl.wrappers.obs_wrapper import MicrogridObsWrapper
from app.src.utils.component_factory import build_components, build_penalties
from app.src.utils.logger import get_logger
from app.src.utils.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()

try:
    import tensorboard  # noqa: F401
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    logger.warning("tensorboard not installed; training will proceed without logging.")


_DEFAULT_CONFIG = {
    "k_history": 5,
    "max_delta": 0.05,
    "rounds": 3,
    "attacker_timesteps": None,
    "victim_timesteps": None,
}

# ---------------------------------------------------------------------------
# Env factories
# ---------------------------------------------------------------------------


def _make_clean_env(config: dict) -> MicrogridEnv:
    comps = build_components(config)
    penalties = build_penalties(config)
    grid = config["grid"]
    system = MicrogridSystem(
        components=comps,
        penalties=penalties,
        max_import_kw=float(grid["max_import_kw"]),
        max_export_kw=float(grid["max_export_kw"]),
        attacker=None,
    )
    return MicrogridEnv(system=system)


def _make_attacked_env(
    config: dict,
    attacker_sac_path: str,
    attacker_normalize_path: str,
    k_history: int,
    max_delta: float,
) -> MicrogridEnv:
    attacker = RLAttacker(
        enabled_surfaces=["observation"],
        model_path=attacker_sac_path,
        vec_normalize_path=attacker_normalize_path,
        k_history=k_history,
        max_delta=max_delta,
    )
    comps = build_components(config)
    penalties = build_penalties(config)
    grid = config["grid"]
    system = MicrogridSystem(
        components=comps,
        penalties=penalties,
        max_import_kw=float(grid["max_import_kw"]),
        max_export_kw=float(grid["max_export_kw"]),
        attacker=attacker,
    )
    return MicrogridEnv(system=system)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def _sac_defaults(device: str = "cuda") -> dict:
    return {
        "device": device,
        "verbose": 0,
        "learning_rate": 1e-4,
        "learning_starts": 5_000,
        "buffer_size": 500_000,
        "batch_size": 128,
        "gamma": 0.995,
        "tau": 0.01,
        "ent_coef": "auto",
        "use_sde": True,
        "use_sde_at_warmup": True,
        "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
    }


def _train_attacker(
    config: dict,
    victim_sac_path: str,
    victim_normalize_path: str,
    k_history: int,
    max_delta: float,
    total_timesteps: int,
    tb_log_dir: str | None,
) -> tuple[SAC, VecNormalize]:
    inner_env = _make_clean_env(config)

    victim_ems = RLEMS(
        model_path=victim_sac_path, vec_normalize_path=victim_normalize_path
    )
    victim_ems.bind_env(inner_env)

    attack_env = AdversarialAttackWrapper(
        env=inner_env,
        victim_ems=victim_ems,
        k_history=k_history,
        max_delta=max_delta,
    )

    vec_env = DummyVecEnv([lambda: attack_env])
    norm_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
    )
    sac_kwargs = _sac_defaults()
    sac_kwargs["tensorboard_log"] = tb_log_dir
    model = SAC("MlpPolicy", norm_env, **sac_kwargs)
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    return model, norm_env


def _train_victim(
    config: dict,
    total_timesteps: int,
    tb_log_dir: str | None,
    attacker_sac_path: str | None = None,
    attacker_normalize_path: str | None = None,
    k_history: int = 5,
    max_delta: float = 0.05,
) -> tuple[SAC, VecNormalize]:
    if attacker_sac_path:
        env = _make_attacked_env(
            config, attacker_sac_path, attacker_normalize_path, k_history, max_delta
        )
    else:
        env = _make_clean_env(config)

    env = MicrogridActionWrapper(env)
    env = MicrogridActionSmoothingWrapper(
        env, smoothing_alpha=settings.default_smoothing_alpha
    )
    env = MicrogridObsWrapper(env)

    if not attacker_sac_path:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"We recommend you to use a symmetric and normalized Box action space",
                category=UserWarning,
                module=r"stable_baselines3\.common\.env_checker",
            )
            check_env(env)

    vec_env = DummyVecEnv([lambda: env])
    norm_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
    )
    sac_kwargs = _sac_defaults()
    sac_kwargs["tensorboard_log"] = tb_log_dir
    model = SAC("MlpPolicy", norm_env, **sac_kwargs)
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    return model, norm_env


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run(
    config: dict | None = None,
    attacker_config: dict | None = None,
    models_dir: str | Path | None = None,
) -> None:
    """Run alternating evolutionary training.

    Parameters
    ----------
    config : dict, optional
        Full YAML config dict. Loaded from ``components.yml`` if ``None``.
    attacker_config : dict, optional
        Attacker hyper-parameters. Supports keys:
        ``k_history`` (default 5), ``max_delta`` (default 0.05),
        ``rounds`` (default 3),
        ``attacker_timesteps`` / ``victim_timesteps`` (default
        ``settings.default_total_timesteps``).
    models_dir : str | Path, optional
        Directory for model files. Defaults to ``settings.default_paths["models"]``.
    """
    config = config if config is not None else load_config()
    cfg = {**_DEFAULT_CONFIG, **(attacker_config or {})}

    models_dir = Path(models_dir or settings.default_paths["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    k_history: int = cfg["k_history"]
    max_delta: float = cfg["max_delta"]
    rounds: int = cfg["rounds"]
    attacker_ts: int = cfg["attacker_timesteps"] or settings.default_total_timesteps
    victim_ts: int = cfg["victim_timesteps"] or settings.default_total_timesteps

    tb_log = (
        str(settings.default_paths["tensorboard"]) if HAS_TENSORBOARD else None
    )

    # ------------------------------------------------------------------
    # Phase 0 — clean victim
    # ------------------------------------------------------------------
    logger.info("Phase 0: Training clean victim (no attacker)")

    v_model, v_norm = _train_victim(
        config,
        total_timesteps=victim_ts,
        tb_log_dir=tb_log,
    )
    _save_round(models_dir, 0, "victim", v_model, v_norm)

    # ------------------------------------------------------------------
    # Alternating rounds
    # ------------------------------------------------------------------
    for i in range(1, rounds + 1):
        # Phase A — train attacker against frozen victim
        logger.info(f"Round {i}A: Training attacker against victim v{i-1}")

        v_path = str(models_dir / _round_name(i - 1, "victim"))
        a_model, a_norm = _train_attacker(
            config,
            victim_sac_path=v_path + ".zip",
            victim_normalize_path=v_path + "_vecnormalize.pkl",
            k_history=k_history,
            max_delta=max_delta,
            total_timesteps=attacker_ts,
            tb_log_dir=tb_log,
        )
        _save_round(models_dir, i, "attacker", a_model, a_norm)

        # Phase B — train victim against frozen attacker
        logger.info(f"Round {i}B: Training victim against attacker v{i}")

        a_path = str(models_dir / _round_name(i, "attacker"))
        v_model, v_norm = _train_victim(
            config,
            total_timesteps=victim_ts,
            tb_log_dir=tb_log,
            attacker_sac_path=a_path + ".zip",
            attacker_normalize_path=a_path + "_vecnormalize.pkl",
            k_history=k_history,
            max_delta=max_delta,
        )
        _save_round(models_dir, i, "victim", v_model, v_norm)

    # ------------------------------------------------------------------
    # Save final models + clean up intermediates
    # ------------------------------------------------------------------
    import time

    ts = time.strftime("%Y%m%d%H%M%S")

    last_a = models_dir / _round_name(rounds, "attacker")
    last_v = models_dir / _round_name(rounds, "victim")

    a_final = models_dir / f"{ts}_attacker_final"
    v_final = models_dir / f"{ts}_victim_final"

    import shutil
    shutil.copy(str(last_a) + ".zip", str(a_final) + ".zip")
    shutil.copy(str(last_a) + "_vecnormalize.pkl", str(a_final) + "_vecnormalize.pkl")
    shutil.copy(str(last_v) + ".zip", str(v_final) + ".zip")
    shutil.copy(str(last_v) + "_vecnormalize.pkl", str(v_final) + "_vecnormalize.pkl")

    for f in models_dir.glob("_round_*"):
        f.unlink()

    logger.info(f"Final models saved to {models_dir.resolve()}")
    logger.info(f"  attacker:  {a_final.name}.zip + {a_final.name}_vecnormalize.pkl")
    logger.info(f"  victim:    {v_final.name}.zip + {v_final.name}_vecnormalize.pkl")


def _round_name(round_idx: int, role: str) -> str:
    return f"_round_{round_idx}_{role}"


def _save_round(
    base_dir: Path,
    round_idx: int,
    role: str,
    model: SAC,
    normalizer: VecNormalize,
) -> None:
    name = _round_name(round_idx, role)
    model.save(str(base_dir / name) + ".zip")
    normalizer.save(str(base_dir / name) + "_vecnormalize.pkl")
    logger.info(f"  Saved {base_dir / name}.zip")


if __name__ == "__main__":
    run()
