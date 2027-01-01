import csv
import json

from app.scripts.shedding_hours import shedding_profile
from app.src.evaluation.benchmark import (
    EPISODE_FIELDS,
    evaluate_scenario,
    load_results,
    run_benchmark,
    run_episode,
    save_results,
)
from app.src.factory import build_env

NOISE = {"name": "noise", "spec": {"type": "noise", "epsilon": 0.1}}
CLEAN = {"name": "none", "spec": None}


def test_scenario_gives_one_complete_row_per_seed(config):
    rows = evaluate_scenario(config, "mpc", NOISE, seeds=[0, 1])
    assert [row["seed"] for row in rows] == [0, 1]
    for row in rows:
        assert set(row) == set(EPISODE_FIELDS)
        assert row["hours"] == config["episode_horizon"]
        assert row["epsilon"] == 0.1
        assert row["total_cost"] >= row["operating_cost"]


def test_unserved_energy_from_charging_at_the_limit_is_avoidable(config):
    class ChargeHard:
        def reset(self):
            pass

        def decide(self, obs):
            return {
                name: {"p_set": -spec["config"]["max_charge_kw"]}
                for name, spec in config["components"].items()
                if spec["type"] == "battery"
            }

    config["episode_horizon"] = 2
    config["grid"]["charge_interlock"] = False
    totals = run_episode(build_env(config), ChargeHard(), seed=0)
    assert totals["unserved_kwh"] > 0
    assert totals["avoidable_unserved_kwh"] == totals["unserved_kwh"]
    assert 0.2 <= totals["mean_soc"] <= 1.0


def test_attacked_scenarios_repeat_exactly(config):
    first = evaluate_scenario(config, "mpc", NOISE, seeds=[3])
    second = evaluate_scenario(config, "mpc", NOISE, seeds=[3])
    assert first == second


def test_benchmark_covers_every_controller_attack_pair(config):
    rows = run_benchmark(config, ["mpc", "mpc_robust"], [CLEAN, NOISE], seeds=[0])
    pairs = {(row["controller"], row["attack"]) for row in rows}
    assert pairs == {
        ("mpc", "none"),
        ("mpc", "noise"),
        ("mpc_robust", "none"),
        ("mpc_robust", "noise"),
    }


def test_save_results_writes_episodes_and_provenance(config, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [str(tmp_path / "evaluate.py"), "--out", "run"])
    rows = run_benchmark(config, ["mpc"], [CLEAN], seeds=[0])
    out = save_results(rows, tmp_path / "run", config, model_paths=[])

    with open(out / "episodes.csv", newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == 1
    assert saved[0]["controller"] == "mpc"

    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["config"]["episode_horizon"] == config["episode_horizon"]
    assert "git_commit" in provenance
    assert provenance["command"] == "evaluate.py --out run"


def test_skipped_scenarios_do_not_run(config):
    skip = frozenset({("mpc", "noise", 0.1)})
    rows = run_benchmark(config, ["mpc"], [CLEAN, NOISE], seeds=[0], skip=skip)
    assert [row["attack"] for row in rows] == ["none"]


def test_extending_a_saved_run_keeps_its_rows_and_records(config, tmp_path):
    config["episode_horizon"] = 24
    first = run_benchmark(config, ["mpc"], [CLEAN], seeds=[0])
    out = save_results(first, tmp_path / "run", config, model_paths=[])
    saved, previous = load_results(out)
    previous["models_sha256"] = {"models/a.zip": "abc"}

    second = run_benchmark(config, ["mpc"], [NOISE], seeds=[0])
    save_results(saved + second, out, config, model_paths=[], previous=previous)

    rows, provenance = load_results(out)
    assert [row["attack"] for row in rows] == ["none", "noise"]
    assert float(rows[0]["total_cost"]) == first[0]["total_cost"]
    assert provenance["models_sha256"] == {"models/a.zip": "abc"}
    assert [run["command"] for run in provenance["earlier_runs"]] == [
        previous["command"]
    ]


def test_shedding_profile_splits_the_shed_energy_by_battery_state(config):
    config["episode_horizon"] = 168
    config["grid"]["charge_interlock"] = False
    profile = shedding_profile(config, "mpc", "bias_optimistic", 0.2, seeds=[0])
    assert profile["unserved_kwh"] > 0
    shares = (
        profile["share_while_charging"]
        + profile["share_while_idle"]
        + profile["share_while_discharging"]
    )
    assert abs(shares - 1.0) < 1e-3
