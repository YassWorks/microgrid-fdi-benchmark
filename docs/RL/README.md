# RL Training & Attack Pipeline

This document covers the Reinforcement Learning infrastructure under `app/src/rl/`.

---

## 1. Training Architecture

We use **Stable-Baselines3** SAC for both the defender (Blue Team) and attacker (Red Team). The environment is a custom Gymnasium env (`MicrogridEnv`) with dict observation and action spaces.

### Observation Wrapper

File: `app/src/rl/wrappers/obs_wrapper.py`

- Flattens the nested dict observation into a fixed-length vector for SAC.
- Walks dict keys in sorted order at every level, so the feature order is deterministic. `MicrogridActionWrapper`, `RLAttacker` and `AdversarialAttackWrapper` use the same sorted order and must stay in sync.

### Action Wrapper

File: `app/src/rl/wrappers/action_wrapper.py`

- Converts SAC's continuous `Box(-5, 5)` output (one scalar per setpoint, components in sorted name order) into per-component setpoint dicts:
  - Generation: sigmoid → `intensity` in `[0, 1]`.
  - Storage: tanh → scale to `[-max_charge_kw, +max_discharge_kw]` → `p_set`.
  - Grid: tanh → scale to `[-max_export_kw, +max_import_kw]` → `p_set`.

### Action Smoothing Wrapper

File: `app/src/rl/wrappers/action_smoothing_wrapper.py`

- Applies exponential moving-average smoothing to the raw SAC action vector before it reaches the action wrapper.
- Formula: `smoothed = (1 - α) * last_action + α * current_action`.
- Training reads `smoothing_alpha` from `settings.default_smoothing_alpha` (env var `DEFAULT_SMOOTHING_ALPHA`); inference (`SacPolicyAdapter.bind_env`) always uses the wrapper's default alpha, so a model trained with another alpha runs with the wrong smoothing.
- Helps avoid oscillating battery, grid, and generation commands.

### SAC Agent

File: `app/src/rl/models/sac_agent.py`

- Training script: creates env with wrappers, trains SAC, saves model + VecNormalize stats.
- Saves once, at the end of training: `models/<timestamp>_sac_microgrid.zip` and `models/<timestamp>_vecnormalize.pkl`. No periodic evaluation or checkpointing.

---

## 2. Inference

File: `app/src/rl/inference.py`

- Loads trained SAC model + VecNormalize wrapper.
- Binds to `MicrogridEnv` for live evaluation.
- Returns the action dict and a per-component setpoint summary (`PolicyPredictionSummary`). Power flows and money come from the env step info.

---

## 3. EMS Implementations

### DeterministicEMS (OR Baseline)

File: `app/src/env/components/ems/deterministic_ems.py`

- A classical baseline that trusts all observations as ground truth.
- Each step it solves a one-step Gurobi LP (`MyopicLPSolver`, `app/src/solver/myopic_lp.py`): grid cost + battery degradation + grid exchange - stored-energy bonus, subject to power balance, battery and grid limits and a no-bankruptcy constraint.
- If the LP is infeasible, ends without an optimal status, or Gurobi fails, it falls back to a heuristic: all generation at full intensity, all batteries at max discharge, grid import capped by balance / price.

### RLEMS (Trained Policy)

File: `app/src/env/components/ems/rl_ems.py`

- Wraps a trained SAC policy for online decision-making.
- Loads model path and VecNormalize statistics from disk.

---

## 4. Attack Framework

File: `app/src/attacks/base.py`

Base class for adversarial attackers:

- `attack_action(ctx, action) -> action`: mutates EMS setpoints before execution.
- `attack_results(results, components, ctx) -> results`: mutates component outputs after stepping.
- `attack_observation(obs) -> obs`: mutates what the EMS sees.

`attack_action` and `attack_results` run in `MicrogridSystem.step`. `attack_observation` runs there for `observation_attack_scope = "system"` (the default, e.g. `NoiseAttacker`), and in `MicrogridEnv._build_observation` for scope `"env"` (`RLAttacker`). `enabled_surfaces` in `components.yml` selects which hooks act.

`RLAttacker` (`app/src/attacks/rl_attacker.py`, attacker type `rl`) only changes observations: it adds a SAC-predicted delta, clipped to `max_delta` in raw units, to the leaf keys in `_SPOOFABLE_LEAF_KEYS` (never inside `action_history`). Its input is the flat observation plus its last `k_history` deltas.

---

## 5. Alternating Training Loop

To avoid the chaos of simultaneous self-play, we use **alternating adversarial training**:

1. Round 0, clean training: train a victim SAC on the clean env.
2. Round i, attack discovery: freeze victim i-1 and train a new attacker SAC from scratch, with reward = minus the victim's env reward (`AdversarialAttackWrapper`).
3. Round i, defense adaptation: freeze attacker i and train a new victim SAC from scratch on the env attacked by `RLAttacker`.
4. Repeat for `rounds` rounds (`attacker_config` key of `run()`, default in `_DEFAULT_CONFIG`, `app/src/attacks/train/alternating_loop.py`). `k_history`, `max_delta` and the per-phase timesteps (`DEFAULT_TOTAL_TIMESTEPS` unless overridden) are the same in every round.

The last attacker and victim are copied to `models/<timestamp>_attacker_final.zip` and `models/<timestamp>_victim_final.zip`, each with a `_vecnormalize.pkl`. The final attacker was trained against the previous round's victim; the final victim was trained against the final attacker only.

---

## 6. Expected Training Effects

After retraining with the full wrapper stack and penalty configuration, the policy should:

- Act more smoothly (no abrupt battery/grid swings).
- Avoid unnecessary battery cycling.
- Reduce renewable curtailment when electricity prices are high.
- Respect safety constraints (blackout, bankruptcy) more reliably.
