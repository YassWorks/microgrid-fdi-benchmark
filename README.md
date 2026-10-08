# SmartGrid-RL-Sec: Adversarial Resilience in Microgrid Control

**Can Reinforcement Learning outperform Operational Research in microgrid EMS control under cyber attacks?**

> **Authors:** Mohamed Yassine Kallel & Aymen Abid  
> **Term:** Spring 2026

---

## The Core Question

Microgrid Energy Management Systems (MEMS) are the digital brains of decentralized power grids. They read real-time sensor data and make automated economic dispatch decisions every hour. Two families of controllers dominate the field:

- **Operational Research (OR)** — deterministic optimization (rule-based, LP/MILP solvers). Fast, interpretable, but blindly trusts every sensor reading.
- **Reinforcement Learning (RL)** — adaptive, data-driven policies that learn from experience. Potentially more robust to anomalies, but black-box and harder to validate.

**Our research question:** When an adversary injects false sensor data (FDI attacks) into the grid, can an RL-based EMS outperform a classical OR-based EMS in terms of financial cost, blackout avoidance, and battery use?

---

## The Threat: Temporal Deception via Adversarial RL

Standard security testing uses random noise — weak, because it ignores coordinated, multi-step strategies. We model the attacker as an **RL agent (Red Team)** that learns to deceive the EMS over time.

The scenario below is the kind of attack the RL attacker is meant to find. It follows no fixed script, and `max_delta` in `components.yml` bounds how far it can shift each reading per step, in raw units.

1. **12:00 PM (Setup):** The attacker spoofs load data, making the EMS believe demand is low.
2. **1:00 PM – 4:00 PM (The Trap):** The EMS, trusting the fake data, exports battery reserves to the national grid for profit.
3. **6:00 PM (Spring):** Evening peak arrives. Solar drops, real demand spikes, prices soar. The battery is depleted. The microgrid must import at peak rates or face **blackout**.

The attacker optimizes for **delayed consequences** — the worst failure happens hours after the injection, making detection nearly impossible with point-in-time monitoring.

---

## The Defense: RL vs. OR under Fire

We compare two Blue Team controllers in the *same* hostile environment:

### Blue Team A: Deterministic OR Baseline
- A deterministic optimization EMS that trusts all observations as ground truth.
- Solves a single-step linear program with Gurobi every hour (`app/src/solver/myopic_lp.py`), with a greedy heuristic fallback when the LP fails.
- **Weakness:** When spoofed data arrives, it has no uncertainty model. It acts on falsehoods as if they were facts.

### Blue Team B: Probabilistic RL Defender
- An RL policy (SAC) trained to maximize long-term reward while implicitly learning data distributions.
- **Strength:** By maximizing expected return over a horizon, the policy naturally discounts outliers and avoids irreversible actions (like fully depleting the battery) when observations look suspicious.

**Evaluation:** Both defenders face the same trained attacker model. It was trained against the RL defender only, so against the OR baseline it is a transfer attack. Metrics include:
- Survival rate: share of episodes that end neither by blackout nor by bankruptcy (balance below zero).
- Money: net grid trading result and final/min balance. Total reward, which includes all penalties, is reported separately.
- Battery use: total battery throughput and SOC/reserve statistics.
- Attack resilience: divergence in performance between clean and attacked scenarios.

---

## Architecture: Single-Bus Physics + Setpoint Control

The simulation uses a **single-bus power balance** model — all components connect to one shared electrical bus:

```
P_generation + P_battery + P_grid = P_load
```

**Sign convention:**
- Generation (solar, wind): positive (source)
- Battery > 0: discharge (source); Battery < 0: charge (sink)
- Grid > 0: import/buy (source); Grid < 0: export/sell (sink)
- Load: always positive demand (sink)

**What the EMS controls:**
- **Renewables:** `intensity` in `[0, 1]` (fraction of available power)
- **Battery:** single signed scalar `p_set` in `[-max_charge, +max_discharge]`
- **Grid:** `p_set` in `[-max_export, +max_import]` (does not change the realized flow, see below)

The EMS sets operating points; physics resolves the rest.

### Grid Resolution (Critical Feature)

The grid acts as a bounded slack bus. The simulator starts from the EMS's chosen `grid.p_set` and resolves imbalance:

1. `imbalance = p_load - p_gen - p_battery - p_grid_set`
2. Deficit (`imbalance > 0`): increase import up to `max_import`. Residual = **blackout**.
3. Surplus (`imbalance < 0`): increase export up to `max_export`. The residual is curtailed from generation, up to the generation actually produced. Battery surplus beyond that is neither curtailed nor recorded.
4. Balanced (`imbalance = 0`): grid stays exactly at `p_grid_set`.

This means:
- The realized grid flow is the bus requirement `p_load - p_gen - p_battery` clamped to `[-max_export, +max_import]`, whatever `grid.p_set` is. The grid setpoint only feeds the action-variation penalty and the renderer.
- Battery and generation setpoints decide the physical outcome. A fooled EMS that mis-dispatches its batteries on spoofed data pays real import costs and blackout or curtailment penalties.
- The causal chain is intact: false observation → wrong decision → real battery depletion → delayed blackout.

---

## Live Rendering

`uv run python -m app.main` opens a real-time Pygame renderer showing:

- **Radial layout:** Auto-scaling ring of component nodes around a central bus. No overlaps.
- **Bidirectional power flows:** Colored arrows (gold=solar, cyan=wind, green=battery, red=load, purple=grid) showing actual direction and magnitude.
- **Requested vs. Actual:** When the EMS intent is overridden by physics, an amber dashed line runs parallel to the actual solid wire.
- **EMS Decision Panel:** Top-right HUD showing per-component setpoints vs. realized power, with bidirectional gauge bars.
- **Zoom & Pan:** Mouse wheel zooms (centered on cursor), left-drag pans. Camera is fully decoupled from simulation speed for smooth UX.
- **Alarms:** Curtailment pulses amber on generators; blackout triggers a red screen flash and auto-pause.

Controls:
- Left-drag: Pan camera
- Scroll: Zoom in/out
- Click slider: Change speed (0.25x – MAX)
- Click PAUSE/PLAY: Freeze/resume
- Window X: Close

---

## Training Pipeline

We use **alternating adversarial training** to avoid the instability of simultaneous self-play:

1. **Base Defender:** Train RL EMS in a clean environment to master baseline economics.
2. **The Attack:** Freeze Defender. Train Red Team RL to exploit its blind spots.
3. **The Patch:** Freeze Attacker. Train a new Defender from scratch against it.
4. Repeat for a fixed number of rounds (`rounds` in `app/src/attacks/train/alternating_loop.py`) with the same attack budget.

---

## Quick Start

Requires Python 3.13 and a Gurobi license. The size-limited license bundled with `gurobipy` is enough for the one-step LP.

```bash
# Install dependencies from pyproject.toml and uv.lock
uv sync

# Live Pygame window (no flags; EMS and attacker come from app/src/config/components.yml)
uv run python -m app.main

# Headless RL vs OR evaluation, clean and attacked (writes reports/attack_robustness/)
uv run python -m app.scripts.evaluate_attack_robustness

# Run tests
uv run pytest -q
```

---

## Project Structure

```
app/scripts/              # Headless RL vs OR evaluation CLI
app/src/env/              # Gymnasium environment + physics
app/src/env/rendering/    # Pygame live renderer
app/src/rl/               # SAC training + wrappers
app/src/attacks/          # RL and noise attackers + alternating training
app/src/solver/           # Myopic Gurobi LP (OR baseline)
app/src/evaluation/       # Robustness metrics
app/src/config/           # YAML component registry
app/tests/                # Physics, EMS, RL pipeline, evaluation and rendering tests
models/                   # Trained SAC models + VecNormalize stats
docs/                     # Architecture docs
```

---

## Deliverables

1. **Python Simulation Sandbox** — Gymnasium-compatible environment with realistic single-bus physics.
2. **RL Attack Framework (Red Team)** — Trained adversarial AI capable of temporal deception FDI attacks.
3. **Probabilistic RL Defender (Blue Team B)** — SAC policy trained via alternating adversarial training.
4. **Deterministic OR Baseline (Blue Team A)** — Myopic Gurobi LP baseline for head-to-head comparison.
5. **Live Diagnostic Renderer** — Interactive Pygame dashboard for real-time inspection of attacks and flows.
6. **Research Report** — Comparative analysis with visual proofs of resilience under adversarial conditions.

---

## Key References

- [Energy Management in Microgrid Systems (MDPI)](https://www.mdpi.com/2673-4826/6/4/73)
- [Machine Learning for Microgrids Resiliency (IEEE PES)](https://ieee-pes.org/trending-tech/machine-learning-for-microgrids-resiliency-stability-control-and-operation/)
- [An End-to-End Approach for Microgrid Probabilistic Forecasting (arXiv)](https://arxiv.org/abs/2512.12755)
- [Multi-Objective Optimization Algorithms for EMS in Microgrids (arXiv)](https://arxiv.org/abs/2505.18210)

Full reading list: `docs/resources.md`
