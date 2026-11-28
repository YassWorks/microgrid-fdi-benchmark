import numpy as np
import pytest

from app.src.attacks.base import BaseAttacker
from app.src.attacks.scripted import BiasAttacker, MixtureAttacker, NoiseAttacker
from app.src.factory import build_attacker, build_env


@pytest.fixture
def env(config):
    env = build_env(config)
    env.reset(seed=0)
    return env


class _Extreme(BaseAttacker):
    def direction(self, true_vector):
        return np.full(len(self.codec.sensor_idx), 5.0)


def test_error_never_exceeds_the_budget(env):
    attacker = _Extreme(0.1)
    attacker.bind(env.codec)
    true = env.true_observation
    attacked = attacker.perturb(true)
    idx = env.codec.sensor_idx
    assert np.all(np.abs(attacked[idx] - true[idx]) <= 0.1 * np.abs(true[idx]) + 1e-6)


def test_clock_is_never_changed(env):
    attacker = _Extreme(0.5)
    attacker.bind(env.codec)
    attacked = attacker.perturb(env.true_observation)
    clock = [i for i, path in enumerate(env.codec.paths) if path[0].startswith("hour")]
    np.testing.assert_array_equal(attacked[clock], env.true_observation[clock])


def test_readings_stay_in_sensor_range(env):
    attacker = _Extreme(0.5)
    attacker.bind(env.codec)
    true = env.true_observation.copy()
    soc = env.codec.paths.index(("battery_1", "soc"))
    true[soc] = 0.9
    assert attacker.perturb(true)[soc] == pytest.approx(1.0)


def test_zero_budget_changes_nothing(env):
    attacker = NoiseAttacker(0.0)
    attacker.bind(env.codec)
    attacker.reset(seed=0)
    np.testing.assert_array_equal(
        attacker.perturb(env.true_observation), env.true_observation
    )


def test_noise_is_reproducible_per_seed(env):
    attacker = NoiseAttacker(0.1)
    attacker.bind(env.codec)
    attacker.reset(seed=5)
    first = attacker.perturb(env.true_observation)
    attacker.reset(seed=5)
    np.testing.assert_array_equal(attacker.perturb(env.true_observation), first)
    attacker.reset(seed=6)
    assert not np.array_equal(attacker.perturb(env.true_observation), first)


def test_optimistic_bias_makes_supply_look_better(env):
    attacker = BiasAttacker(0.1, "optimistic")
    attacker.bind(env.codec)
    true = env.true_observation
    attacked = attacker.perturb(true)
    index = env.codec.paths.index
    assert attacked[index(("load_1", "power"))] < true[index(("load_1", "power"))]
    assert attacked[index(("battery_1", "soc"))] > true[index(("battery_1", "soc"))]
    assert attacked[index(("price", "price"))] < true[index(("price", "price"))]

    opposite = BiasAttacker(0.1, "pessimistic")
    opposite.bind(env.codec)
    assert (
        opposite.perturb(true)[index(("load_1", "power"))]
        > true[index(("load_1", "power"))]
    )


def test_mixture_runs_clean_and_attacked_episodes(env):
    mixture = MixtureAttacker([BiasAttacker(0.1)], clean_prob=0.5)
    mixture.bind(env.codec)
    mixture.reset(seed=0)
    changed = []
    for _ in range(40):
        mixture.reset()
        attacked = mixture.perturb(env.true_observation)
        changed.append(not np.array_equal(attacked, env.true_observation))
    assert any(changed) and not all(changed)


def test_build_attacker_from_spec():
    assert build_attacker(None) is None
    assert build_attacker({"type": "none"}) is None
    assert isinstance(build_attacker({"type": "noise", "epsilon": 0.1}), NoiseAttacker)
    with pytest.raises(ValueError):
        build_attacker({"type": "unknown", "epsilon": 0.1})
