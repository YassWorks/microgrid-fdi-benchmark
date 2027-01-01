import csv

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from app.src.attacks.rl_attacker import RLAttacker
from app.src.ems.rl import RLEMS
from app.src.factory import build_ems, build_env
from app.src.rl import train
from app.src.rl.envs import AttackEnv, ControlEnv, battery_action


def test_battery_action_scales_to_device_limits(config):
    env = build_env(config)
    action = battery_action(env, np.array([1.0, -1.0, 0.5]))
    assert float(action["battery_1"]["p_set"][0]) == pytest.approx(75.0)
    assert float(action["battery_2"]["p_set"][0]) == pytest.approx(-125.0)
    assert float(action["battery_3"]["p_set"][0]) == pytest.approx(25.0)
    assert env.action_space.contains({**env.action_space.sample(), **action})


def test_control_env_passes_sb3_checker(config):
    check_env(ControlEnv(build_env(config)))


def test_attack_env_passes_sb3_checker(config):
    check_env(AttackEnv(build_env(config), build_ems(config, "mpc"), epsilon=0.1))


def test_attack_env_reward_is_the_victim_cost(config):
    env = AttackEnv(build_env(config), build_ems(config, "mpc"), epsilon=0.1)
    env.reset(seed=0)
    before = env.env.cumulative_cost
    _, reward, _, _, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert reward == pytest.approx(env.env.cumulative_cost - before)


def test_training_config_randomises_initial_charge_only_in_its_copy(config):
    training = train.training_config(config)
    assert training["episode_horizon"] == train.TRAIN_EPISODE_HOURS
    assert "init_soc_range" in training["components"]["battery_1"]["config"]
    assert "init_soc_range" not in config["components"]["battery_1"]["config"]


def test_train_save_load_roundtrip(config, tmp_path, monkeypatch):
    monkeypatch.setitem(train.SAC_KWARGS, "learning_starts", 50)
    monkeypatch.setitem(train.SAC_KWARGS, "buffer_size", 1_000)

    controller = tmp_path / "rl"
    train.train_controller(config, controller, timesteps=80, seed=0)
    ems = RLEMS(config, controller)
    env = build_env(config)
    obs, _ = env.reset(seed=0)
    assert env.action_space.contains({**env.action_space.sample(), **ems.decide(obs)})

    attacker_path = tmp_path / "atk"
    train.train_attacker(config, ems, 0.1, attacker_path, timesteps=80, seed=0)
    attacker = RLAttacker(0.1, attacker_path)
    attacked_env = build_env(config, attacker=attacker)
    attacked_env.reset(seed=0)
    idx = attacked_env.codec.sensor_idx
    true = attacked_env.true_observation
    seen = attacked_env.codec.flatten(attacked_env._observe())
    assert np.all(np.abs(seen[idx] - true[idx]) <= 0.1 * np.abs(true[idx]) + 1e-6)

    # The training view applies the same policy output to the same readings.
    attack_env = AttackEnv(build_env(config), ems, epsilon=0.1)
    attack_env.reset(seed=0)
    attack_env._puppet.next_direction = attacker.direction(true)
    np.testing.assert_allclose(attack_env._puppet.perturb(true), seen, rtol=1e-6)

    hardened = tmp_path / "rl_adv"
    train.train_controller(
        config, hardened, timesteps=40, seed=0, attacker=attacker, init=controller
    )
    assert hardened.with_name("rl_adv.zip").exists()


def test_training_writes_a_validation_curve_and_keeps_the_strongest_attacker(
    config, tmp_path, monkeypatch
):
    monkeypatch.setitem(train.SAC_KWARGS, "learning_starts", 50)
    monkeypatch.setitem(train.SAC_KWARGS, "buffer_size", 1_000)
    monkeypatch.setattr(train, "VALIDATION_SEEDS", [2000])
    monkeypatch.setattr(train, "TRAIN_EPISODE_HOURS", 24)
    saved = []
    original = train.SAC.save
    monkeypatch.setattr(
        train.SAC,
        "save",
        lambda self, path: saved.append(self.num_timesteps) or original(self, path),
    )

    out = tmp_path / "atk"
    victim = build_ems(config, "mpc")
    train.train_attacker(config, victim, 0.1, out, 90, seed=0, validate_every=30)
    with open(f"{out}_curve.csv", encoding="utf-8") as f:
        curve = [
            (int(r["timesteps"]), float(r["validation_cost_per_day"]))
            for r in csv.DictReader(f)
        ]
    assert [steps for steps, _ in curve] == [30, 60, 90]
    assert saved[-1] == max(curve, key=lambda point: point[1])[0]


def test_relative_reward_only_removes_the_cost_of_idle_batteries(config):
    plain = ControlEnv(build_env(config))
    relative = ControlEnv(build_env(config), relative=True)
    plain.reset(seed=3)
    relative.reset(seed=3)
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(24):
        action = rng.uniform(-1, 1, 3).astype(np.float32)
        gaps.append(relative.step(action)[1] - plain.step(action)[1])

    idle = ControlEnv(build_env(config))
    idle.reset(seed=3)
    still = np.zeros(3, dtype=np.float32)
    costs = [-idle.step(still)[1] for _ in range(24)]
    np.testing.assert_allclose(gaps, costs, rtol=1e-6)


def test_attacker_reward_can_be_measured_against_idle_batteries(config):
    ems = build_ems(config, "mpc")
    plain = AttackEnv(build_env(config), ems, 0.1)
    relative = AttackEnv(build_env(config), build_ems(config, "mpc"), 0.1, True)
    still = np.zeros(plain.action_space.shape, dtype=np.float32)
    plain.reset(seed=3)
    relative.reset(seed=3)

    idle = ControlEnv(build_env(config))
    idle.reset(seed=3)
    idle_cost = -idle.step(np.zeros(3, dtype=np.float32))[1]
    gap = plain.step(still)[1] - relative.step(still)[1]
    assert gap == pytest.approx(idle_cost)


def test_attacker_continues_from_a_saved_attacker(config, tmp_path, monkeypatch):
    monkeypatch.setitem(train.SAC_KWARGS, "learning_starts", 50)
    monkeypatch.setitem(train.SAC_KWARGS, "buffer_size", 1_000)
    victim = build_ems(config, "mpc")
    first, second = tmp_path / "e20", tmp_path / "e10"
    train.train_attacker(config, victim, 0.2, first, 60, seed=0, validate_every=30)
    train.train_attacker(
        config, victim, 0.1, second, 60, seed=0, init=first, validate_every=30
    )
    with open(f"{second}_curve.csv", encoding="utf-8") as f:
        assert [int(r["timesteps"]) for r in csv.DictReader(f)] == [30, 60]
