# RL Training & Attack Pipeline

This document covers the Reinforcement Learning infrastructure under `app/src/rl/`.

---

## 1. Training Architecture

We use **Stable-Baselines3** SAC for both the defender (Blue Team) and attacker (Red Team). The environment is a custom Gymnasium env (`MicrogridEnv`) with dict observation and action spaces.

### Observation Wrapper

File: `app/src/rl/wrappers/obs_wrapper.py`

- Flattens the nested dict observation into a fixed-length vector for SAC.
- Preserves ordering so the policy receives a deterministic feature vector.

### Action Wrapper

File: `app/src/rl/wrappers/action_wrapper.py`

- Converts SAC's continuous `Box(-1, 1)` output into per-component setpoint dicts:
  - Generation: sigmoid → `intensity` in `[0, 1]`.
  - Storage / Grid: tanh → scale to `[-max, +max]` → `p_set`.

### Action Smoothing Wrapper

File: `app/src/rl/wrappers/action_smoothing_wrapper.py`

- Applies exponential moving-average smoothing to the raw SAC action vector before it reaches the action wrapper.
- Formula: `smoothed = (1 - α) * last_action + α * current_action`.
- Default `smoothing_alpha = 0.7` (configurable via `settings.default_smoothing_alpha`).
- Helps avoid oscillating battery, grid, and generation commands.
- Makes training and inference behavior consistent.

### SAC Agent

File: `app/src/rl/models/sac_agent.py`

- Training script: creates env with wrappers, trains SAC, saves model + VecNormalize stats.
- Supports periodic evaluation and checkpointing.

---

## 2. Inference

File: `app/src/rl/inference.py`

- Loads trained SAC model + VecNormalize wrapper.
- Binds to `MicrogridEnv` for live evaluation.
- Reports per-step setpoints, power flows, and financial metrics.

---

## 3. EMS Implementations

### DeterministicEMS (Rule-Based / OR Baseline)

File: `app/src/env/components/ems/deterministic_ems.py`

- A classical baseline that trusts all observations as ground truth.
- Future integration with Gurobi LP solver for optimal dispatch.
- Emits setpoints based on greedy heuristics (charge when price is low, discharge when high, etc.).

### RLEMS (Trained Policy)

File: `app/src/env/components/ems/rl_ems.py`

- Wraps a trained SAC policy for online decision-making.
- Loads model path and VecNormalize statistics from disk.
- Adapts to distributional shifts implicitly via value function uncertainty.

---

## 4. Attack Framework

File: `app/src/attacks/base.py`

Base class for adversarial attackers:

- `attack_action(ctx, action) -> action`: mutates EMS setpoints before execution.
- `attack_results(results, components, ctx) -> results`: mutates component outputs after stepping.
- `attack_observation(obs) -> obs`: mutates what the EMS sees.

All three hooks are wired into `MicrogridSystem.step`, enabling flexible FDI strategies.

---

## 5. Alternating Training Loop

To avoid the chaos of simultaneous self-play, we use **alternating evolutionary training**:

1. **Phase 1 — Clean Training:** Train `RLEMS` in a benign environment to learn baseline economics.
2. **Phase 2 — Attack Discovery:** Freeze `RLEMS`. Train Red Team attacker to exploit its blind spots.
3. **Phase 3 — Defense Adaptation:** Freeze attacker. Retrain `RLEMS` against the discovered attack distribution.
4. **Repeat:** Iterate phases 2–3, increasing attack sophistication each cycle.

This creates a battle-hardened defender that generalizes to unseen adversarial strategies.

---

## 6. Expected Training Effects

After retraining with the full wrapper stack and penalty configuration, the policy should:

- Act more smoothly (no abrupt battery/grid swings).
- Avoid unnecessary battery cycling.
- Reduce renewable curtailment when electricity prices are high.
- Respect safety constraints (blackout, bankruptcy) more reliably.
