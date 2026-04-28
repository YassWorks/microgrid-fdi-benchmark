# SmartGrid-RL-Sec: Automated Red Teaming & Probabilistic Defense

**Discovering Delayed-Action Cyber Vulnerabilities & Evaluating Resilient Grid Orchestration**

> **Authors:** Mohamed Yassine Kallel & Ayman Abid  
> **Term:** Spring 2026

## The Bigger Picture: Motivation & Real-World Impact

As the world accelerates its transition to renewable energy, power grids are evolving from massive, centralized systems into decentralized **Microgrids** driven by Distributed Energy Resources (DERs) like solar panels and local battery storage. To manage this complexity, grids are becoming entirely digitized, relying on a **Microgrid Energy Management System (MEMS)**—a digital brain that reads real-time sensor data and makes automated, high-stakes economic decisions.

**The Problem:** The digitization of critical infrastructure creates a massive attack surface. Traditional engineering security relies on testing systems with random noise or static errors. However, random noise is fundamentally weak; it completely misses the threat of a strategic, coordinated adversary. If a hacker successfully executes a **False Data Injection (FDI) attack**—spoofing sensor data to trick the grid—they can cause catastrophic localized power outages, massive financial damage, and equipment degradation.

**Our Solution:** This project bridges **AI Safety** and **Critical Infrastructure Defense**. We are building a dual-agent framework featuring:

1. **The Red Team (Attacker):** An Adversarial Reinforcement Learning (RL) agent designed to discover complex, multi-step vulnerabilities (Temporal Deception) that standard testing misses.
2. **The Blue Team (Defender):** A newly trained Probabilistic AI model evaluated head-to-head against rigid Deterministic models to prove that uncertainty-aware orchestration is the only way to secure future power grids.

---

## Project Overview & Core Paradigms

### 1. The Threat: Adversarial RL & Temporal Deception

To build a stronger shield, we must first forge a smarter sword. Standard grid software easily filters out random glitches. To find true, hidden vulnerabilities, we replicate the mindset of an advanced, patient attacker (an Advanced Persistent Threat).

We utilize Reinforcement Learning because it inherently masters **delayed consequences**. Instead of trying to crash the system instantly, our RL agent optimizes for _Temporal Deception_—manipulating data now to cause a catastrophic failure hours later, while remaining completely undetected.

**The Anatomy of the Attack:**

- **12:00 PM (The Setup):** The Red Team RL agent injects subtle, false data into smart meters, tricking the MEMS into believing local energy demand is drastically lower than reality.
- **1:00 PM - 4:00 PM (The Victim's Mistake):** Relying on this deterministic, spoofed data, the grid's management software concludes it has excess stored energy. To optimize costs, it blindly sells its battery reserves back to the national grid for a minor profit.
- **6:00 PM (The Trap Springs):** Evening arrives. Solar generation drops, actual building power demand naturally spikes, and market electricity prices hit their peak.
- **The Consequence:** The microgrid attempts to draw from its battery, only to find it entirely depleted. The system is forced into emergency protocol, buying power from the national grid at exorbitant peak rates, resulting in massive financial loss and potential blackout conditions.

### 2. The Defense: Probabilistic vs. Deterministic Orchestration

Currently, most grid orchestrators act as **Deterministic** models. They blindly trust the data they are fed (point estimates) and execute rigid optimization algorithms. When fed spoofed data by our RL agent, they make catastrophic decisions.

We propose replacing this with a **Probabilistic AI Orchestrator**.

- **Why Probabilistic?** A probabilistic model doesn't just read "Demand = 100kW." It calculates uncertainty, confidence intervals, and historical variances. If sensor data suddenly diverges from probabilistic expectations, the model naturally absorbs and neutralizes the adversarial data, avoiding extreme, irreversible actions (like dumping the entire battery).
- **The Comparative Analysis:** We are pitting the traditional Deterministic model head-to-head against our Probabilistic model in the exact same hostile, RL-attacked environment to measure:
    - **Safety & Resilience:** How well it ignores spoofed data and maintains grid stability.
    - **Cost Efficiency & Sustainability:** How well it protects the battery lifespan, maximizes green energy usage, and avoids reliance on expensive national grid power.

---

## Methodology: How We Build & Train the Models

Training two opposing AI agents in a shared environment is notoriously difficult. We evaluated three architectural approaches:

- _Option A (Sequential):_ Train attacker, freeze, train defender. (Result: Overfitting. Defender only memorizes one attack).
- _Option B (Simultaneous/Self-Play):_ Train both at once. (Result: Complete chaos/Non-stationarity. Agents fall into a "forgetting loop" and fail to learn basic grid operations).

**Our Chosen Approach: Option C - Alternating Training (Evolutionary Hybrid)**
To ensure both stability and robust, battle-hardened defense, we utilize an alternating, step-by-step evolutionary training loop:

1.  **Base Defender:** Train the Probabilistic AI in a clean environment to master baseline grid economics and renewable routing.
2.  **The Attack:** Freeze the Defender. Unleash the Red Team RL agent to probe, learn, and exploit the Defender's blind spots.
3.  **The Patch:** Freeze the Attacker. Unfreeze the Defender, forcing it to adapt its probabilistic weights to patch the newly discovered vulnerabilities.
4.  **The Escalation:** Iteratively repeat steps 2 and 3, steadily increasing the sophistication of both agents.

---

## System Architecture & Environment

Our custom Python Simulation Sandbox models a realistic Microgrid environment consisting of 4 interacting components:

1.  **Generators (Renewables):** Solar/Wind inputs based on weather/time-of-day data.
2.  **Consumers (Local Demand):** The hospital, factory, or neighborhood requiring consistent, uninterrupted power.
3.  **Battery (Storage):** The critical buffer system. Degrades over time; acts as the primary target for the Red Team.
4.  **National Grid (Market Pricing):** The external energy market with fluctuating peak/off-peak pricing metrics.

---

## Project Deliverables

At the end of this 8-week timeline, we will deliver a highly functional software suite and academic-grade proofs:

1. **Python Simulation Sandbox:** A fully realized OpenAI Gym / Gymnasium compatible environment simulating the 4 core microgrid components.
2. **RL Attack Framework (Red Team):** The fully trained adversarial AI capable of temporal deception and multi-step FDI attacks.
3. **Probabilistic Model (Blue Team):** The newly trained orchestrator built via the Alternating Training methodology.
4. **Diagnostic Software Prototype:** A GUI/CLI tool allowing engineers to load microgrid profiles and watch the Adversarial AI interact with it in real-time, logging "Clean" vs "Attacked" operational costs.
5. **Proof-of-Concept Research Report:** Featuring critical visual proofs:
    - _The Baseline Graph:_ Normal 48-hour operation.
    - _The Deception Graph:_ Side-by-side mapping of the exact moment of sensor trickery and the resulting battery collapse hours later.
    - _The Cost-of-Discovery Metric:_ Statistical proof that RL finds flaws exponentially faster than traditional random-noise testing.
