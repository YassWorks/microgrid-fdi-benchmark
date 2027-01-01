# Tripwires: diff signal, why it is dangerous here, deep check

Match the diff against these rows. A tripped wire means: run the deep check. Re-verify file references if the code moved.

## Config and models

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `config.yml` `components:` added, removed or renamed | Every saved model fits one observation and action layout. `ObsCodec` orders readings by sorted name, so a rename can keep the vector size and still move inputs to other slots | Compare `ObsCodec(...).paths` before and after. Any change means every model in `models/` must be retrained |
| `config.yml` `costs:` or `grid:` | The env charges these; the MPC minimises the same values through `build_ems`; RL models and attackers were trained on the old ones | Saved models are stale until retrained. Do MPC and RL still optimise the same cost? |
| `config.yml` `controllers:` | Names used by training and evaluation commands and recorded in results | Every saved results folder that names the controller still means the same thing |
| New or changed file in `models/` | Models are ignored by git and published as a release asset, so a diff never shows them | Both `.zip` and `_vecnormalize.pkl` present and from the same training run. Hashes match `models_sha256` in the `provenance.json` of the results that cite them |

## Simulator

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `microgrid_system.py` `step` | Defines the power balance, unserved load, curtailment and cost for every controller | `test_env.py` balance and cost tests still hold. The MPC rows in `mpc.py` (`_build_model`) mirror the same balance and cost |
| `microgrid.py` `step` or `_observe` order | The observation must describe the hour the next action dispatches | `test_observation_shows_the_hour_that_is_dispatched_next`. The attacker must act on the observation only, never on the plant |
| Any `advance`, `reset` or `forecast` in `components/` | The MPC forecasts with the same component classes. A model change without the matching forecast change makes the planner systematically wrong | Step the env for a few hundred hours and compare `MPCEMS._forecast` with the load and generation that follow: the error should have a mean near 0 |
| Random draws added or removed in a component | Seeds pair scenarios: the same seed must give the same weather for every controller and attack | `test_same_seed_gives_same_weather_whatever_the_controller_does`. Draws must not depend on actions or on the attacker |
| `observation_spec` | Changes the vector layout for RL controllers and attackers, and the set of readings an attacker can falsify | Saved models invalid. Is the new reading meant to be attackable? |
| `battery.py`, `storage/base.py` | Charge limits and efficiency are mirrored by hand in the MPC energy rows | Same formulas on both sides, same efficiency direction (charge stores `p * eff`, discharge draws `p / eff`) |

## Controllers

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `ems/mpc.py` | The OR side of the whole comparison. Column and row indices are hand-computed | Clean run has zero unserved energy; the robust variant has zero under `bias_optimistic` at its design epsilon (`test_mpc.py`) |
| `ems/mpc.py` reads anything but `observation` | The planner must see the plant only through the (possibly falsified) observation | No access to live component state such as `battery.soc` |
| `rl/envs.py` `battery_action`, `ems/rl.py`, `rl/policy.py` | Training and inference must map policy outputs to setpoints the same way | Both go through `battery_action`; `SavedPolicy` normalises with `training = False` and predicts deterministically |

## Attacks and training

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `attacks/base.py` `perturb` | Defines the threat model in the paper: relative error up to epsilon per reading, clock untouched | `test_attacks.py` budget and clock tests. The budget described in `docs/attacks.md` still true |
| `rl/envs.py` `AttackEnv` | Attacker training and `RLAttacker` inference must feed the policy the same vector and apply its output the same way | Both use `BaseAttacker.perturb` on `env.true_observation` |
| A change applied to one controller family only | The comparison requires the same attack, seeds and cost for all controllers | `evaluate_scenario` builds env and attacker the same way for every controller |
| `rl/train.py` `SAC_KWARGS`, `training_config` | Changes what "the RL controller" and "the learned attacker" mean | Training settings in `docs/` still true; existing models were trained with the old values |

## Evaluation and tests

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `evaluation/benchmark.py` metrics | These are the paper's numbers | `operating_cost` excludes the value-of-lost-load charge, `total_cost` includes it. Loss-of-load threshold unchanged |
| `scripts/make_figures.py` | Turns results into the paper's tables and figures | Every aggregate states its n and how RL training seeds are combined |
| `app/tests/**` | CI runs ruff and pytest on every PR and on push to `main` | Would the test fail if the fix were reverted? Run `uv run pytest -q` locally |
