# Tripwires: diff signal, why it is dangerous here, deep check

Match the diff against these rows. A tripped wire means: run the deep check. Re-verify file:line references if the code moved.

## Config and models

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `components.yml` `components:` added, removed or renamed | Every saved model fits one observation and action layout. A rename that changes sort order keeps the dimension and loads silently with inputs in the wrong slots | Does any model in `components.yml` still match? Build the env, load the EMS and attacker, run 5 steps. Same dimension is not enough: compare the sorted key lists before and after |
| `components.yml` `ems:` or `attacker:` model paths | Picks which results the paper describes | Both the `.zip` and its `_vecnormalize.pkl` exist and come from the same training run (same timestamp prefix) |
| New or changed file in `models/` | Binary, unreviewable, 4 to 5 MB each | Referenced by `components.yml`? Otherwise it should not be committed |
| `penalties:` values | Shapes the RL reward, so the attacker's objective (minus victim reward) too. The LP reads `battery_degradation_penalty_per_kwh` and `grid_exchange_penalty_per_kwh` | Saved models were trained on the old values; results are stale until retrained. Do RL and OR still optimize comparable economics? |
| `components.yml` `grid:` `initial_balance`, or code that builds `MicrogridEnv` or `DeterministicEMS` outside `component_factory` | The env divides the balance by it for `obs["balance"]`; `component_factory.build_ems` passes it to the LP, which multiplies `obs["balance"]` back to money for its bankruptcy constraint | Env and LP get the same value? A `DeterministicEMS` built without it gets a scale of 1.0. LP fallback rate before and after (recipe 1) |

## Simulator

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `microgrid_system.py` `step` order or grid resolution | Defines physics, blackout and curtailment for both controllers; attacks hook in at fixed points | `test_microgrid_env_flow.py` invariants still hold. Where does each attack surface now apply, before or after the power balance? |
| Any component reading `ctx["time"]` | `time` is the absolute step, not the hour | Uses `time % 24` where a daily cycle is meant? Recipe 3 in `claim-audit/references/recipes.md` |
| `observation_spec`, `_build_observation`, new obs key | Changes the flattened layout for the RL EMS and the attacker; may add a spoofable leaf | Saved models invalid? `_SPOOFABLE_LEAF_KEYS` still the intended set? `obs_history` buffers reset in `reset`? |
| `battery.py`, `storage/base.py` | SOC limits and efficiency are mirrored by hand in `myopic_lp.py` (`charge_limit`, `discharge_limit`) | Same formulas on both sides, same efficiency direction (charge stores `p * eff`, discharge draws `p / eff`) |
| `reward.py` | The only reward; the attacker maximizes its negative | Change mirrored in `docs/reward/README.md`? Every term in `reward_components` in `microgrid.py`? Old numbers stale |

## Controllers

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `myopic_lp.py` | The OR baseline the whole comparison rests on. It reads the normalized `obs["balance"]` and rescales it to money by `penalties["initial_balance"]`, which `component_factory.build_ems` injects | Units of every observation field it reads (normalized vs raw). Fallback rate before and after (recipe 1) |
| Any wrapper in `app/src/rl/wrappers/` | The stack is built three times: `sac_agent.py`, `alternating_loop.py`, `inference.py:bind_env` | All three in sync, including `smoothing_alpha` (inference uses the default 0.7, training reads `.env`) |
| `rl_ems.py`, `inference.py` | Deterministic policy at inference; smoothing state must reset per episode | `reset()` reaches the smoothing wrapper; `VecNormalize` loaded with `training=False` |

## Attacks and training

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `rl_attacker.py` or `adversarial_wrapper.py` | Inference and training compute the attacker's input separately (`_build_obs_structure` from a dict vs `_compute_structure` from a space) | Same N and M on both sides for the current config; delta history order and padding identical |
| `_SPOOFABLE_LEAF_KEYS` or `max_delta` | Changes the attacker's action size (retrain) or the threat model. `max_delta` is in raw units | Effect per channel (recipe 2); paper text describing the budget still true |
| Attack applied to only one EMS type | The comparison requires the same attack on both | Check `evaluation/robustness.py:evaluate_scenario` builds the attacker the same way for both |
| `alternating_loop.py` round logic or file names | Final models are copied from `_round_<n>_*` and the intermediates deleted | Right round copied; `_vecnormalize.pkl` paired with its own model |

## Evaluation and tests

| Diff signal | Why dangerous here | Deep check |
|---|---|---|
| `evaluation/robustness.py` metrics | These are the paper's numbers | Survival defined as reaching 720 steps everywhere? Means over episodes of different length flagged? Sibling metrics agree |
| `app/tests/**` | CI (`.github/workflows/ci.yml`) runs ruff and pytest on every PR and on push to `main` | Would the test fail if the fix were reverted? Run `uv run pytest -q` locally |
| `settings.py`, `.env.example` | `.env` overrides defaults silently; `.env.example` and `.env` disagree on `DEFAULT_TOTAL_TIMESTEPS` | Which value did the last training actually use? |
