import pandas as pd
import pytest

from app.scripts.make_figures import (
    METRICS,
    attack_class,
    attack_target,
    design_budget_rows,
    family,
    family_summary,
    lost_load_rows,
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
        ("models/atk_mpc_e10_r1", "mpc"),
        ("models/atk_mpc_robust_e20_r0", "mpc_robust"),
        ("models/atk_mpc_headroom_20_e10_r0", "mpc_headroom_20"),
        ("models/atk_rl_s3_e10_r0", "rl"),
        ("models/atk_rl_adv_s1_e20_r1", "rl_adv"),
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
        ("mpc", "models/atk_mpc_e10_r1", "learned"),
        ("mpc", "models/atk_mpc_robust_e10_r0", "transfer"),
        ("mpc_robust", "models/atk_mpc_e10_r0", "transfer"),
        ("models/rl_s0", "models/atk_rl_s0_e10_r0", "learned"),
        ("models/rl_s0", "models/atk_rl_s1_e10_r0", "transfer"),
        ("models/rl_s0", "models/atk_rl_pre_s0", "transfer"),
        ("models/rl_s0", "models/atk_rl_adv_s0_e10_r0", "transfer"),
        ("models/rl_adv_s1", "models/atk_rl_adv_s1_e10_r0", "learned"),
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
                "attack": "models/atk_mpc_e10_r0",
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
        0.2: "models/atk_mpc_e10_r0",
    }


def test_family_summary_averages_instances_under_their_own_costliest_attack():
    def row(controller, attack, total, unserved):
        return {
            "controller": controller,
            "attack": attack,
            "epsilon": 0.0 if attack == "none" else 0.1,
            "total": total,
            "unserved_kwh": unserved,
        }

    episodes = pd.DataFrame(
        [
            row("models/rl_s0", "none", 1.0, 0.0),
            row("models/rl_s1", "none", 3.0, 2.0),
            row("models/rl_s0", "noise", 5.0, 4.0),
            row("models/rl_s0", "models/atk_rl_s0_e10_r0", 9.0, 10.0),
            row("models/rl_s1", "noise", 8.0, 20.0),
            row("models/rl_s1", "models/atk_rl_s1_e10_r0", 6.0, 7.0),
        ]
    )
    episodes["family"] = episodes["controller"].map(family)
    episodes["class"] = episodes.apply(attack_class, axis=1)
    for metric in METRICS:
        if metric != "unserved_kwh":
            episodes[metric] = episodes["total"]

    episodes = pd.concat([episodes.assign(seed=seed) for seed in (1000, 1001)])

    summary = family_summary(scenario_means(episodes), episodes).set_index(
        ["column", "epsilon"]
    )
    assert summary.loc[("clean", 0.0), "unserved_kwh_mean"] == 1.0
    assert summary.loc[("learned", 0.1), "unserved_kwh_mean"] == 8.5
    strongest_row = summary.loc[("strongest", 0.1)]
    assert strongest_row["n"] == 2
    assert strongest_row["unserved_kwh_mean"] == 15.0
    assert strongest_row["unserved_kwh_min"] == 10.0
    assert strongest_row["unserved_kwh_max"] == 20.0
    assert strongest_row["unserved_kwh_low"] == 10.0
    assert strongest_row["unserved_kwh_high"] == 20.0


def test_lost_load_price_changes_the_costliest_attack():
    means = pd.DataFrame(
        {
            "family": "mpc",
            "controller": "mpc",
            "class": ["noise", "bias"],
            "epsilon": 0.1,
            "operating_cost_per_day": [20.0, 0.0],
            "unserved_kwh": [0.0, 120.0],
        }
    )
    rows = lost_load_rows(means, 0.1).set_index("price")["total_cost_per_day"]
    assert rows[1] == 20.0
    assert rows[10] == 40.0


def test_design_budget_rows_use_only_the_attacks_every_design_faced():
    def row(controller, attack, epsilon, total):
        return {
            "controller": controller,
            "attack": attack,
            "epsilon": epsilon,
            "total_cost_per_day": total,
        }

    means = pd.DataFrame(
        [
            row("mpc_robust", "none", 0.0, 1.0),
            row("mpc_robust", "noise", 0.1, 2.0),
            row("mpc_robust", "models/atk_mpc_robust_e10_r0", 0.1, 5.0),
            row("mpc_robust", "models/atk_mpc_e10_r0", 0.1, 9.0),
            row("mpc_robust_20", "bias_optimistic", 0.1, 3.0),
            row("models/rl_s0", "noise", 0.1, 7.0),
        ]
    )
    picked = design_budget_rows(means)
    assert list(zip(picked["design_budget"], picked["epsilon"], picked["attack"])) == [
        (0.1, 0.0, "none"),
        (0.1, 0.1, "models/atk_mpc_robust_e10_r0"),
        (0.2, 0.1, "bias_optimistic"),
    ]
