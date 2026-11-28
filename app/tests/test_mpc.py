import numpy as np
import pytest

from app.src.attacks.scripted import BiasAttacker
from app.src.ems.mpc import _hour_of_day
from app.src.evaluation.benchmark import run_episode
from app.src.factory import build_ems, build_env


def test_hour_is_decoded_from_the_clock():
    for hour in range(24):
        angle = 2 * np.pi * hour / 24
        obs = {
            "hour_sin": np.array([np.sin(angle)], dtype=np.float32),
            "hour_cos": np.array([np.cos(angle)], dtype=np.float32),
        }
        assert _hour_of_day(obs) == hour


def test_action_respects_battery_limits(config):
    env = build_env(config)
    ems = build_ems(config, "mpc")
    obs, _ = env.reset(seed=0)
    for _ in range(24):
        action = ems.decide(obs)
        assert env.action_space.contains(action)
        obs, _, _, _, _ = env.step(action)


def test_clean_mpc_serves_all_load(config):
    env = build_env(config)
    totals = run_episode(env, build_ems(config, "mpc"), seed=0)
    assert totals["unserved_kwh"] == 0.0


def test_mpc_beats_doing_nothing(config):
    class Idle:
        def reset(self):
            pass

        def decide(self, obs):
            return {}

    env = build_env(config)
    idle = run_episode(env, Idle(), seed=0)
    mpc = run_episode(env, build_ems(config, "mpc"), seed=0)
    assert mpc["total_cost"] < idle["total_cost"]


def test_robust_mpc_serves_all_load_under_optimistic_bias(config):
    config["episode_horizon"] = 168
    plain = run_episode(
        build_env(config, attacker=BiasAttacker(0.1)), build_ems(config, "mpc"), seed=0
    )
    robust = run_episode(
        build_env(config, attacker=BiasAttacker(0.1)),
        build_ems(config, "mpc_robust"),
        seed=0,
    )
    assert plain["unserved_kwh"] > 1.0
    assert robust["unserved_kwh"] == pytest.approx(0.0, abs=1e-3)


def test_unknown_controller_name_is_rejected(config):
    with pytest.raises(ValueError):
        build_ems(config, "does_not_exist")


def test_episode_result_does_not_depend_on_earlier_episodes(config):
    env = build_env(config)
    ems = build_ems(config, "mpc")
    alone = run_episode(env, build_ems(config, "mpc"), seed=5)
    run_episode(env, ems, seed=4)
    assert run_episode(env, ems, seed=5) == alone
