import pytest

from app.src.factory import build_ems, build_env


def test_rule_charges_from_surplus_and_discharges_into_deficit(config):
    env = build_env(config)
    ems = build_ems(config, "rule")
    obs, _ = env.reset(seed=0)
    signs = set()
    for _ in range(48):
        load = sum(obs[n]["power"][0] for n in ems.loads)
        generation = sum(obs[n]["available_power"][0] for n in ems.gens)
        action = ems.decide(obs)
        assert env.action_space.contains(action)
        battery = sum(action[n]["p_set"][0] for n in ems.batteries)
        wanted = min(max(load - generation, -ems.max_charge), ems.max_discharge)
        assert battery == pytest.approx(wanted, abs=1e-3)
        signs.add(battery > 0)
        obs, _, _, _, _ = env.step(action)
    assert signs == {True, False}
