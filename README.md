# SmartGrid-RL-Sec: Adversarial Resilience in Microgrid Control

**Can Reinforcement Learning outperform Operational Research in microgrid EMS control under cyber attacks?**

> **Authors:** Mohamed Yassine Kallel & Ayman Abid  
> **Term:** Spring 2026

---

## The Core Question

Microgrid Energy Management Systems (MEMS) are the digital brains of decentralized power grids. They read real-time sensor data and make automated economic dispatch decisions every hour. Two families of controllers dominate the field:

- **Operational Research (OR)** — deterministic optimization (rule-based, LP/MILP solvers). Fast, interpretable, but blindly trusts every sensor reading.
- **Reinforcement Learning (RL)** — adaptive, data-driven policies that learn from experience. Potentially more robust to anomalies, but black-box and harder to validate.

**Our research question:** When an adversary injects false sensor data (FDI attacks) into the grid, can an RL-based EMS outperform a classical OR-based EMS in terms of financial cost, blackout avoidance, and battery longevity?

---

## The Threat: Temporal Deception via Adversarial RL

Standard security testing uses random noise — weak, because it ignores coordinated, multi-step strategies. We model the attacker as an **RL agent (Red Team)** that learns to deceive the EMS over time.

**The Anatomy of the Attack:**

1. **12:00 PM (Setup):** The attacker spoofs load data, making the EMS believe demand is low.
2. **1:00 PM – 4:00 PM (The Trap):** The EMS, trusting the fake data, exports battery reserves to the national grid for profit.
3. **6:00 PM (Spring):** Evening peak arrives. Solar drops, real demand spikes, prices soar. The battery is depleted. The microgrid must import at peak rates or face **blackout**.

The attacker optimizes for **delayed consequences** — the worst failure happens hours after the injection, making detection nearly impossible with point-in-time monitoring.

---

## The Defense: RL vs. OR under Fire

We compare two Blue Team controllers in the *same* hostile environment:

### Blue Team A: Deterministic OR Baseline
- A classical rule-based EMS that trusts all observations as ground truth.
- Uses optimization heuristics (or future LP/Gurobi integration) to dispatch setpoints.
- **Weakness:** When spoofed data arrives, it has no uncertainty model. It acts on falsehoods as if they were facts.

### Blue Team B: Probabilistic RL Defender
- An RL policy (SAC) trained to maximize long-term reward while implicitly learning data distributions.
- **Strength:** By maximizing expected return over a horizon, the policy naturally discounts outliers and avoids irreversible actions (like fully depleting the battery) when observations look suspicious.

**Evaluation:** Both defenders are exposed to the *same* Red Team attack distribution. Metrics include:
- **Survival rate:** Episodes completed without blackout.
- **Financial cost:** Net energy trading cost + penalties.
- **Battery health:** Cumulative degradation from deep cycles.
- **Attack resilience:** Divergence in performance between clean and attacked scenarios.

---

## Architecture: Single-Bus Physics + Setpoint Control

The simulation uses a **single-bus power balance** model — all components connect to one shared electrical bus:

```
P_generation + P_battery + P_grid = P_load
```

**Sign convention:**
- Generation (solar, wind): positive (source)
- Battery > 0: discharge (source); Battery < 0: charge (sink)
- Grid > 0: import/buy (sink); Grid < 0: export/sell (source)
- Load: always positive demand (sink)

**What the EMS controls:**
- **Renewables:** `intensity` in `[0, 1]` (fraction of available power)
- **Battery:** single signed scalar `p_set` in `[-max_charge, +max_discharge]`
- **Grid:** `p_set` in `[-max_export, +max_import]`

No routing matrix. No explicit source-to-sink paths. The EMS sets operating points; physics resolves the rest.

### Grid Resolution (Critical Feature)

The simulator does **not** treat the grid as pure slack. It starts from the EMS's chosen `grid.p_set` and resolves imbalance:

1. `imbalance = p_load - p_gen - p_battery - p_grid_set`
2. Deficit (`imbalance > 0`): increase import up to `max_import`. Residual = **blackout**.
3. Surplus (`imbalance < 0`): increase export up to `max_export`. Residual = **curtailment**.
4. Balanced (`imbalance = 0`): grid stays exactly at `p_grid_set`.

This means:
- A smart EMS that sets grid close to the physical requirement sees no override and no penalties.
- A fooled EMS that sets grid wrong based on spoofed data learns from real financial consequences.
- The causal chain is intact: false observation → wrong decision → real battery depletion → delayed blackout.

---

## Live Rendering

The simulation includes a real-time Pygame renderer (`--render human`) showing:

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

We use **alternating evolutionary training** to avoid the instability of simultaneous self-play:

1. **Base Defender:** Train RL EMS in a clean environment to master baseline economics.
2. **The Attack:** Freeze Defender. Train Red Team RL to exploit its blind spots.
3. **The Patch:** Freeze Attacker. Retrain Defender against the discovered attack distribution.
4. **Escalation:** Repeat, steadily increasing attack sophistication.

---

## Quick Start

```bash
# Run with live rendering
uv run python -m app.main --render human --episodes 1

# Run headless (fast)
uv run python -m app.main --episodes 5

# Run tests
uv run pytest -q
```

---

## Project Structure

```
app/src/env/              # Gymnasium environment + physics
app/src/env/rendering/    # Pygame live renderer
app/src/rl/               # SAC training + wrappers
app/src/attacks/          # Adversarial attack base classes
app/src/config/           # YAML component registry
app/tests/                # Physics invariants + rendering tests
docs/                     # Architecture docs
```

---

## Deliverables

1. **Python Simulation Sandbox** — Gymnasium-compatible environment with realistic single-bus physics.
2. **RL Attack Framework (Red Team)** — Trained adversarial AI capable of temporal deception FDI attacks.
3. **Probabilistic RL Defender (Blue Team B)** — SAC policy trained via alternating evolution.
4. **Deterministic OR Baseline (Blue Team A)** — Rule-based / LP solver baseline for head-to-head comparison.
5. **Live Diagnostic Renderer** — Interactive Pygame dashboard for real-time inspection of attacks and flows.
6. **Research Report** — Comparative analysis with visual proofs of resilience under adversarial conditions.

---

## Key References

- [Energy Management in Microgrid Systems (MDPI)](https://www.mdpi.com/2673-4826/6/4/73)
- [Machine Learning for Microgrids Resiliency (IEEE PES)](https://ieee-pes.org/trending-tech/machine-learning-for-microgrids-resiliency-stability-control-and-operation/)
- [An End-to-End Approach for Microgrid Probabilistic Forecasting (arXiv)](https://arxiv.org/abs/2512.12755)
- [Multi-Objective Optimization Algorithms for EMS in Microgrids (arXiv)](https://arxiv.org/abs/2505.18210)

Full reading list: `docs/resources.md`
