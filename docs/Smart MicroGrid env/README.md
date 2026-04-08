# Documentation: Smart Microgrid Components

## 1. Environment & Physical Modeling

These modules define the "Ground Truth" of the simulation before any adversarial manipulation occurs.

According to research, we are going to follow this Micro grid architecture to simulate ressources in Smart MicroGrids

![Smart MicroGrid Architecture](../assets/chp_microgrids.png)


### 1.1 System Architecture Diagram
This diagram shows how the modular components interact within the Gymnasium environment.

![System Architecture Diagram](../assets/SystemArchitectureDiagram.png)

You can check the code source of this diagram in `Docs/codes/SystemArchitectureDiagram.puml`

### 1.2 Weather Simulator (`src/env/components/weather.py`)
Uses a sine-wave function to model diurnal temperature cycles and a Beta distribution ($\beta(2, 5)$) for cloud cover.

**Interpretation:**  
The Beta distribution is chosen because it naturally skews toward lower values, representing a realistic distribution of cloud density.

---

### 1.3 Energy Generation (`src/env/components/generators.py`)
Models renewable output based on environmental inputs. Solar production is daylight-dependent, while wind output follows a cubic relationship with wind speed.

**Interpretation:**  
The cubic wind relation reflects the physics of power extraction from air mass; this creates high volatility, which is a key "stressor" for the RL agent.

---

### 1.4 Load Dynamics (`src/env/components/load.py`)
Simulates a demand curve with specific morning and evening Gaussian peaks.

**Interpretation:**  
These peaks (e.g., at 8:00 AM and 7:00 PM) represent critical testing periods where the grid is most vulnerable to FDI attacks.

---

### 1.5 Dynamic Pricing (`src/env/components/pricing.py`)
Implements a peak-hour pricing logic where electricity costs double during evening hours.

**Interpretation:**  
This provides the "Economic Incentive" for the attacker; by spoofing load data during peak times, the Red Team can force the Blue Team into expensive, sub-optimal purchasing decisions.

---

## 2. Energy Storage & Balance

### 2.1 Battery Model (`src/env/components/battery.py`)
A realistic class managing State of Charge (SOC), charge/discharge efficiency (set at 95%), and operational constraints.

**Interpretation:**  
The energy loss during storage means the agent must decide if the "cost of storage" is cheaper than the "cost of grid electricity" at any given time.

---

### 2.2 Power Balance (`src/env/components/power_balance.py`)
A utility function that calculates the deficit or surplus by comparing total load against total supply.

**Interpretation:**  
This is the core "System Health" indicator. A persistent deficit leads to high penalties, simulating a blackout risk.

---

## 3. The Gymnasium Environment (`src/env/components/smart_microgrid_env.py`)

This is the "Orchestrator" that bridges the physical world and the AI agents.

- **Observation Space:**  
  A 7-dimensional vector including time, battery SOC, and capacities (Check code for more details).

- **Action Space:**  
  A 3-dimensional continuous box controlling the battery, grid usage, and CHP output (how many energy we have/ we can provide).

- **Reward Function:**  
  Calculated as the negative of the total operational cost, with heavy penalties for failing to meet load deficits (We have to test the existant reward function and ameliorate it later).

**Interpretation:**  
By making the reward equal to negative cost, the RL agent's goal of "maximizing reward" aligns perfectly with "minimizing operational expenditure".

---

## 4. Research Interpretations: Deterministic vs. Probabilistic

### 4.1 Sensor Uncertainty & FDI Attacks
The `add_noise` function in `utils/noise.py` simulates sensor uncertainty using Gaussian noise.

**Interpretation:**  
Deterministic controllers often treat the current observation as "the absolute truth". Our research tests if a probabilistic model (the Blue Team) can recognize that a sudden, sharp change in "Load" or "Cloud Cover" is likely an attack rather than a physical reality.

---

### 4.2 Adversarial Training (Escalation)
The code is structured to allow the environment to stay "fixed" while the observation inputs are modified by an external attacker.

**Interpretation:**  
Success is measured by the Robustness Score. If the Blue Team maintains a low Failure Rate and high Renewable Usage even when the Red Team is injecting maximum noise, the probabilistic approach is proven superior for critical infrastructure.

---

## 5. Evaluation Matrix

| Code Component        | Metric Influenced     | Research Insight |
|----------------------|----------------------|-----------------|
| `battery.py`         | Battery Health       | Does probabilistic control reduce "jittery" charging, extending lifespan? |
| `pricing.py`         | Total Cost           | Can the agent predict and avoid peak-cost periods despite FDI attacks? |
| `power_balance.py`   | Energy Imbalance     | How often does the system reach a critical state under attack? |


## 6. Testing the developed ``SmartGridEnv`` :

### 6.1. Functionality Overview

This script serves as a validation layer for the ``SmartMicrogridEnv``. Its primary purpose is to simulate the physical interactions of the grid under a baseline ***"random"*** control strategy.

To run the simulation, ensure you are in the root directory of your project and execute:

```bash
python test/test_env.py
```
By running 3 episodes, you can observe how different weather seeds (cloud and wind) affect the total reward even when actions are random.


# Ressources :

[CHP's Role in a Smart MicroGrid](hthttps://www.epa.gov/chp/chps-role-providing-reliability-and-resiliency)

