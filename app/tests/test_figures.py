import pandas as pd
import pytest

from app.scripts.make_figures import (
    attack_class,
    attack_target,
    family,
    scenario_means,
    strongest,
)


@pytest.mark.parametrize(
    ("controller", "expected"),
    [
        ("mpc", "mpc"),
        ("mpc_robust", "mpc_robust"),
        ("models/rl_s0", "rl"),
        ("models/rl_adv_s2", "rl_adv"),
        ("models/rl_pre_s1", "rl_pre"),
    ],
)
def test_family(controller, expected):
    assert family(controller) == expected


@pytest.mark.parametrize(
    ("attack", "expected"),
    [
        ("noise", None),
        ("bias_optimistic", None),
        ("models/atk_mpc_s1", "mpc"),
        ("models/atk_mpc_robust_s0", "mpc_robust"),
        ("models/atk_mpc_robust_e20_s0", "mpc_robust"),
        ("models/atk_rl_s0", "rl"),
        ("models/atk_rl_adv_e05_s0", "rl_adv"),
        ("models/atk_rl_pre_s2", "rl_pre"),
    ],
)
def test_attack_target(attack, expected):
    assert attack_target(attack) == expected


@pytest.mark.parametrize(
    ("controller", "attack", "expected"),
    [
        ("mpc", "none", "none"),
        ("mpc", "noise", "noise"),
        ("mpc", "bias_pessimistic", "bias"),
        ("mpc", "models/atk_mpc_s2", "learned"),
        ("mpc", "models/atk_mpc_robust_s0", "transfer"),
        ("mpc_robust", "models/atk_mpc_s0", "transfer"),
        ("models/rl_s0", "models/atk_rl_s0", "learned"),
        ("models/rl_s0", "models/atk_rl_s1", "transfer"),
        ("models/rl_s0", "models/atk_rl_pre_s0", "transfer"),
        ("models/rl_s0", "models/atk_rl_adv_s0", "transfer"),
        ("models/rl_adv_s1", "models/atk_rl_adv_s1", "learned"),
    ],
)
def test_attack_class(controller, attack, expected):
    row = {"controller": controller, "attack": attack, "family": family(controller)}
    assert attack_class(row) == expected


def test_strongest_picks_the_costliest_attack_per_controller_and_budget():
    episodes = pd.DataFrame(
        [
            {"controller": "mpc", "attack": "noise", "epsilon": 0.1, "total": 5.0},
            {
                "controller": "mpc",
                "attack": "bias_optimistic",
                "epsilon": 0.1,
                "total": 9.0,
            },
            {
                "controller": "mpc",
                "attack": "bias_optimistic",
                "epsilon": 0.2,
                "total": 20.0,
            },
            {
                "controller": "mpc",
                "attack": "models/atk_mpc_s0",
                "epsilon": 0.2,
                "total": 30.0,
            },
        ]
    )
    episodes["family"] = episodes["controller"].map(family)
    episodes["class"] = episodes.apply(attack_class, axis=1)
    for metric in (
        "operating_cost_per_day",
        "total_cost_per_day",
        "unserved_kwh",
        "avoidable_unserved_kwh",
        "loss_of_load_hours",
        "mean_soc",
    ):
        episodes[metric] = episodes["total"]

    picked = strongest(scenario_means(episodes), ["noise", "bias", "learned"])
    assert dict(zip(picked["epsilon"], picked["attack"], strict=True)) == {
        0.1: "bias_optimistic",
        0.2: "models/atk_mpc_s0",
    }
