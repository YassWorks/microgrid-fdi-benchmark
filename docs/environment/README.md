# Microgrid Simulation Environment

Implementation-level reference for the microgrid simulation under `app/src/env`.

---

## 1. System Overview

Three layers:

- **Environment API:** `MicrogridEnv` wraps the simulator with Gymnasium-compatible `reset` and `step`.
- **System orchestration:** `MicrogridSystem` executes all components, applies optional attacks, resolves power balance via single-bus physics, and emits aggregate metrics.
- **Component layer:** typed components (generation, storage, load, external) implement `step(ctx, setpoints) -> dict`.

Execution is synchronous and single-step. At each step:

1. Context is built (`time`, RNG, `dt_hours`).
2. External components (weather, price) step first and inject data into context.
3. Physical components step with EMS setpoints.
4. Optional attacker mutates action, results, or observations.
5. Single-bus power balance is resolved: `gen + battery + grid = load`.
6. Curtailment or blackout is applied if imbalance persists after grid clamping.
7. Financial accounting, penalties, and observation are computed.

---

## 2. Core Classes and Contracts

### `BaseComponent`

File: `app/src/env/components/base.py`

- Shared interface: `reset(ctx)` and `step(ctx, setpoints) -> dict`.
- Holds `name`, `type`, `config`.
- `observation_spec` declares per-component observation bounds.

### `MicrogridSystem`

File: `app/src/env/composite/microgrid_system.py`

- Constructor accepts:
  - `components: dict[str, BaseComponent-like]`
  - `penalties: dict`
  - `max_import_kw`, `max_export_kw`
  - `attacker: BaseAttacker | None`
- `reset(ctx)` propagates to all components.
- `step(ctx, action, previous_action=None)` returns:

~~~python
{
    "generation": float,
    "load_demand": float,
    "battery_power": float,
    "grid_power": float,
    "curtailed_kwh": float,
    "import_cost": float,
    "export_revenue": float,
    "grid_financial_delta": float,
    "curtailment_penalty": float,
    "battery_degradation_penalty": float,
    "grid_exchange_penalty": float,
    "blackout": float,
    "blackout_penalty": float,
    "action_variation_penalty": float,
    "observation": dict,
    "component_results": dict[str, dict],
    "reward": float,
}
~~~

**Power sign convention:**
- Generation: positive (source)
- Battery > 0: discharge (source); Battery < 0: charge (sink)
- Grid > 0: import (sink); Grid < 0: export (source)
- Load: always positive (sink)

**Grid resolution logic:**
1. Compute `imbalance = load - gen - battery - grid_set`
2. Deficit: increase import up to `max_import`. Residual = blackout.
3. Surplus: increase export up to `max_export`. Residual = curtailment.
4. The actual `grid_power` may differ from the EMS's `grid_set`.

### `MicrogridEnv`

File: `app/src/env/microgrid.py`

Implements Gymnasium `Env` with:

- `metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}`
- `action_space = spaces.Dict({component_name: spaces.Dict({"intensity": Box(...)})})` for generation, `{"p_set": Box(...)}` for storage and grid.
- `observation_space = spaces.Dict({global_keys} | {per_component_keys})`
- `step(action)` returns `(obs, reward, terminated, truncated, info)`
  - `reward` comes from `compute_reward(out)`.
  - `terminated` on blackout or bankruptcy.
  - `truncated` when `time >= episode_horizon`.
  - `info` is full `MicrogridSystem.step` output.

**Rendering:**
- `render_mode="human"` opens a Pygame window with live radial diagram.
- `render_mode="rgb_array"` returns `np.ndarray[H, W, 3]` per frame.
- Camera supports pan (left-drag), zoom (mouse wheel), and speed control (slider).

### Reward

File: `app/src/env/evaluation/reward.py`

~~~python
reward = (
    grid_financial_delta
    - curtailment_penalty
    - battery_degradation_penalty
    - grid_exchange_penalty
    - action_variation_penalty
)
~~~

- `grid_financial_delta = export_revenue - import_cost`
- `curtailment_penalty`: cost of wasted renewable energy, scaled by price.
- `battery_degradation_penalty`: `abs(p_battery) * rate`
- `grid_exchange_penalty`: `abs(p_grid) * rate` (incentivizes islanding)
- `action_variation_penalty`: penalizes large changes from one action to the next to encourage smooth policies.

**How the curtailment penalty works:**
- Low price → normal curtailment penalty.
- High price (above `curtailment_price_reference`) → stronger curtailment penalty.
- This teaches the policy to preserve renewable energy when it is economically valuable.

---

## 3. Component Taxonomy

### 3.1 Generation

Base file: `app/src/env/components/generation/base.py`

- `BaseGenerationComponent` stores `capacity_kw`.
- Action: `intensity` in `[0, 1]` (fraction of available power).

#### SolarProduction

File: `app/src/env/components/generation/solar.py`

~~~
daylight = max(0, sin((time - 6) / 12 * pi))
available = capacity_kw * daylight * (1 - cloud_cover)
actual_power = available * intensity
~~~

#### WindProduction

File: `app/src/env/components/generation/wind.py`

~~~
available = capacity_kw * clip((wind_speed / 12)^3, 0, 1)
actual_power = available * intensity
~~~

### 3.2 Storage

Base file: `app/src/env/components/storage/base.py`

Validates: `capacity_kwh > 0`, `efficiency in (0,1]`, `max_charge_kw >= 0`, `max_discharge_kw >= 0`, `init_soc in [0,1]`.

#### Battery

File: `app/src/env/components/storage/battery.py`

- Action: single signed scalar `p_set`.
  - `p_set > 0`: discharge (source)
  - `p_set < 0`: charge (sink)
  - `p_set == 0`: idle
- Physical limits enforced:
  - Power clipped to `[-max_charge_kw, +max_discharge_kw]`.
  - Charge capped by remaining SOC headroom (`full_soc_threshold`).
  - Discharge capped by current SOC above `min_discharge_soc`.
  - Round-trip efficiency applied to stored/withdrawn energy.
- Returns: `{"power": actual_net_power, "soc": current_soc}`

### 3.3 Load

Base file: `app/src/env/components/load/base.py`

#### LoadComponent

File: `app/src/env/components/load/load.py`

- Uncontrollable. Demand is purely a function of time + Gaussian noise.
- Base load with morning, afternoon, and evening peaks.
- Returns: `{"power": demand_kW}`

### 3.4 External Data

Base file: `app/src/env/components/external/base.py`

#### PriceData

File: `app/src/env/components/external/pricing.py`

- Synthetic TOU-like price with evening peak amplification.
- Returns: `{"price": $/kWh}`

#### WeatherData

File: `app/src/env/components/external/weather.py`

- Generates `temperature`, `cloud_cover`, `wind_speed`.
- Injected into context for generation components.

### 3.5 EMS

Base file: `app/src/env/components/ems/base.py`

- `decide(observation) -> action_dict` is the interface.
- `RLEMS`: loads a trained SAC policy for setpoint decisions.
- `DeterministicEMS`: thin wrapper that delegates to a configurable `BaseSolver` strategy.

#### Solver Strategy (OR Baseline)

File: `app/src/solver/myopic_lp.py`

The deterministic EMS uses a **strategy pattern** so solvers can be swapped via config:

- `BaseSolver` defines `solve(observation, component_types) -> dict`.
- `MyopicLPSolver` (default) builds a fresh Gurobi LP per step:
  - **Decision vars**: one signed scalar per battery & grid, one intensity `[0,1]` per generator.
  - **Internal reformulation**: battery and grid signed vars are split into positive/negative parts inside the LP so absolute-value penalties become linear.
  - **Power balance equality**: `sum(gen) + sum(battery) + grid = total_load`.
  - **Bankruptcy hard constraint**: `balance - price * grid_import >= 0`.
  - **Objective**: minimise `price*import + battery_degradation*|P_batt| + grid_exchange*|P_grid| - price*export`.
  - **Fallback**: if the LP is infeasible (supply deficit or unaffordable import), a greedy safe heuristic is returned instead, and the reason is surfaced as a one-step temporary note in the renderer.
- The EMS wrapper is fully **adaptive**: it inspects the observation dict and `component_types` to discover any number of generators, batteries, or loads at runtime.

---

## 4. Configuration and Factory Pipeline

### Registry

File: `app/src/config/component_registry.py`

- Maps logical type keys (`solar`, `battery`, `load`, etc.) to classes.

### YAML spec

File: `app/src/config/components.yml`

Schema:

~~~yaml
ems:
  type: rl          # or deterministic
  config:
    model_path: models/..._sac_microgrid.zip
    vec_normalize_path: models/..._vecnormalize.pkl

solver:
  type: myopic_lp   # strategy for deterministic EMS

components:
  solar_1:
    type: solar
    config:
      capacity_kw: 100
  battery_1:
    type: battery
    config:
      capacity_kwh: 100
      init_soc: 0.5
      max_charge_kw: 20
      max_discharge_kw: 20
      efficiency: 0.95
  load_1:
    type: load
    config: {}

grid:
  max_import_kw: 100
  max_export_kw: 100
  initial_balance: 1000.0

penalties:
  curtailment_penalty_per_kwh: 0.1
  battery_degradation_penalty_per_kwh: 0.05
  grid_exchange_penalty_per_kwh: 0.02
~~~

### Build process

File: `app/src/utils/component_factory.py`

- `build_components(config)`: resolves class via registry, instantiates every component.
- `build_system(config)`: creates `MicrogridSystem` with components, penalties, and grid limits.
- `build_env(config, render_mode=None)`: creates `MicrogridEnv`.
- `build_ems(config)`: creates `RLEMS` or `DeterministicEMS` based on YAML. For deterministic mode it also reads the top-level `solver` block and passes penalties.

### Penalty configuration keys

These keys live under the `penalties:` block in `app/src/config/components.yml`.

| Key | Purpose |
| --- | --- |
| `blackout_penalty_per_kwh` | Penalizes unmet demand very strongly. |
| `bankruptcy_penalty_per_kwh` | Penalizes negative financial balance. |
| `action_variation_penalty_per_unit` | Penalizes rapid action changes. |
| `curtailment_penalty_per_kwh` | Penalizes renewable energy that is not used. |
| `curtailment_price_reference` | Price threshold used to scale curtailment penalty. |
| `curtailment_price_sensitivity` | Controls how much the curtailment penalty grows when price is above the reference. |
| `battery_degradation_penalty_per_kwh` | Penalizes battery usage to reduce unnecessary cycling. |
| `grid_exchange_penalty_per_kwh` | Penalizes heavy import/export reliance. |

---

## 5. Data Flow at Each Step

1. `MicrogridEnv.step(action)` increments `time`.
2. Action dict is forwarded to `MicrogridSystem.step(ctx, action)`.
3. External components step → weather/price injected into `ctx`.
4. Physical components step with EMS setpoints → raw results.
5. Attacker mutates results (optional).
6. Aggregates computed: `p_gen`, `p_load`, `p_battery`.
7. Grid setpoint extracted from action; imbalance resolved.
8. Curtailment or blackout applied.
9. Financial accounting: import cost, export revenue, penalties.
10. Observation built from all component outputs.
11. Attacker mutates observation (optional).
12. Reward computed from financials and penalties.
13. Termination checked (blackout / bankruptcy).

---

## 6. Rendering System

File: `app/src/env/rendering/renderer.py`

Live visualization features:

- **Radial layout:** Auto-scales ring radius with component count to prevent overlaps.
- **Central bus node:** White square labeled "BUS".
- **Component nodes:** Color-coded (gold=solar, cyan=wind, green=battery, red=load, purple=grid).
- **Bidirectional flows:** Colored arrows traveling along wires, size proportional to `|power|`.
- **Requested vs. actual:** Amber dashed line parallel to actual solid line when EMS intent is overridden.
- **EMS panel:** Top-right HUD listing per-component setpoints vs. realized power with mini gauge bars.
- **Legend:** Top-left explaining wire styles.
- **Controls:** Left-drag pan, scroll zoom (mouse-centered), speed slider, pause/play.
- **Alarms:** Curtailment pulses amber; blackout triggers red flash and auto-pause.

---

## 7. End-to-End Usage

### Minimal manual assembly

~~~python
from app.src.env.microgrid import MicrogridEnv
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.load import LoadComponent

components = {
    "solar_1": SolarProduction("solar_1", {"capacity_kw": 80}),
    "battery_1": Battery("battery_1", {
        "capacity_kwh": 120,
        "init_soc": 0.5,
        "max_charge_kw": 20,
        "max_discharge_kw": 20,
        "efficiency": 0.95,
    }),
    "load_1": LoadComponent("load_1", {}),
}

system = MicrogridSystem(
    components=components,
    penalties={"curtailment_penalty_per_kwh": 0.1},
)
env = MicrogridEnv(system=system, episode_horizon=24)

obs, info = env.reset(seed=7)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
~~~

### Build from configuration

~~~python
from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_env

config = load_config()
env = build_env(config, render_mode="human")

obs, _ = env.reset(seed=123)
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
~~~

---

## 8. Writing New Components

1. Subclass the relevant base class and implement `step(ctx, setpoints) -> dict`.
2. Respect power sign convention.
3. Return a stable output schema (at least `power`).
4. Register type in `COMPONENT_REGISTRY`.
5. Add config entry in `components.yml`.
6. Add tests.

### Template

~~~python
from app.src.env.components.base import BaseComponent


class MyComponent(BaseComponent):
    def __init__(self, name: str, config=None):
        super().__init__(name=name, type="custom", config=config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        power = 0.0  # follow sign convention
        return {"power": power}
~~~

---

## 9. Testing

Current tests:

- `app/tests/test_env_check.py`: Gymnasium API compliance (`check_env`).
- `app/tests/test_microgrid_env_flow.py`: Physics invariants:
  - Power balance holds every step.
  - Battery SOC moves correctly with charge/discharge.
  - Grid respects `[-max_export, +max_import]`.
  - Battery power within individual component limits.
  - Observation matches info aggregates.
- `app/tests/test_rendering.py`: Rendering tests:
  - Layout math (no overlaps, auto-scaling).
  - Flow animation (arrows, dashed lines).
  - Widget logic (slider, pause button).
  - Data extraction (numpy array handling, price parsing).
  - End-to-end RGB frame generation.

Run all:

~~~bash
uv run pytest -q
~~~

---

## 10. Known Behavioral Notes

- `grid_power` in info may differ from the EMS's requested `grid.p_set` because the imbalance resolver overrides it.
- **Blackout** (supply < demand) terminates the episode immediately. The penalty is computed system-side and applied env-side.
- **Bankruptcy** (balance < 0) also terminates immediately with a penalty proportional to the shortfall.
- Battery discharge is physically blocked when `SOC <= min_discharge_soc`, even if the EMS requests it.
- Generation curtailment occurs when surplus exceeds `max_export + battery charge headroom`.

---

## 11. Internal References

Primary implementation files:

- `app/src/env/microgrid.py`
- `app/src/env/composite/microgrid_system.py`
- `app/src/env/components/base.py`
- `app/src/env/components/generation/solar.py`
- `app/src/env/components/generation/wind.py`
- `app/src/env/components/storage/battery.py`
- `app/src/env/components/load/load.py`
- `app/src/env/components/external/pricing.py`
- `app/src/env/components/external/weather.py`
- `app/src/env/evaluation/reward.py`
- `app/src/env/rendering/renderer.py`
- `app/src/config/component_registry.py`
- `app/src/config/components.yml`
- `app/src/utils/component_factory.py`
- `app/src/env/components/ems/deterministic_ems.py`
- `app/src/env/components/ems/rl_ems.py`
- `app/src/solver/base.py`
- `app/src/solver/myopic_lp.py`
- `app/tests/test_microgrid_env_flow.py`
- `app/tests/test_rendering.py`
- `app/tests/test_deterministic_ems.py`
