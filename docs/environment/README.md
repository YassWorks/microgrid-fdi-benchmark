# Microgrid Simulation Environment

Implementation-level reference for the microgrid simulation under `app/src/env`.

---

## 1. System Overview

Three layers:

- **Environment API:** `MicrogridEnv` wraps the simulator with Gymnasium-compatible `reset` and `step`.
- **System orchestration:** `MicrogridSystem` executes all components, applies optional attacks, resolves power balance via single-bus physics, and emits aggregate metrics.
- **Component layer:** typed components (generation, storage, load, external) implement `step(ctx, setpoints) -> dict`.

Execution is synchronous and single-step. At each step:

1. Context is built: `time` (absolute step count), RNG, `dt_hours`, `balance`, `initial_balance`.
2. Optional attacker mutates the action.
3. External components (weather, price) step and inject data into context.
4. Physical components step with EMS setpoints; optional attacker mutates their results.
5. Single-bus power balance is resolved: `gen + battery + grid = load`.
6. Curtailment or blackout is applied if imbalance persists after grid clamping.
7. Financial accounting, penalties, reward, and observation are computed. A system-scope attacker mutates the observation here; an env-scope attacker (`RLAttacker`) mutates it after the env adds its global keys.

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
    "available_generation_power": float,
    "battery_power": float,
    "grid_power": float,
    "curtailed_kwh": float,
    "price": float,
    "time": int,  # hour of day (ctx["time"] % 24)
    "import_cost": float,
    "export_revenue": float,
    "grid_financial_delta": float,
    "current_balance": float,
    "initial_balance": float,
    "projected_balance": float,
    "curtailment_penalty": float,
    "battery_degradation_penalty": float,
    "grid_exchange_penalty": float,
    "soc_centering_penalty": float,
    "balance_reserve_penalty": float,
    "battery_reserve_penalty": float,
    "blackout": float,
    "blackout_penalty": float,
    "action_variation_penalty": float,
    "observation": dict,
    "component_results": dict[str, dict],
    "reward": float,
    # plus the penalty settings read this step (curtailment and reserve rates)
}
~~~

**Power sign convention:**
- Generation: positive (source)
- Battery > 0: discharge (source); Battery < 0: charge (sink)
- Grid > 0: import (source); Grid < 0: export (sink)
- Load: always positive (sink)

**Grid resolution logic:**
1. Compute `imbalance = load - gen - battery - grid_set`, with `grid_set` clamped to the grid limits.
2. Deficit: increase import up to `max_import`. Residual = blackout.
3. Surplus: increase export up to `max_export`. The residual is curtailed from generation, capped at the actual generation power. Surplus beyond that (from battery discharge) is neither curtailed nor recorded, and the power balance does not close on that step.
4. The realized `grid_power` is `load - gen - battery` (gen after curtailment) clamped to `[-max_export, +max_import]`, whatever `grid.p_set` is.

### `MicrogridEnv`

File: `app/src/env/microgrid.py`

Implements Gymnasium `Env` with:

- `metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}`
- `action_space = spaces.Dict({component_name: spaces.Dict({"intensity": Box(...)})})` for generation, `{"p_set": Box(...)}` for storage and grid.
- `observation_space = spaces.Dict({global_keys} | {per_component_keys})`
- `step(action)` returns `(obs, reward, terminated, truncated, info)`
  - `reward` is `compute_reward(out)` minus the termination penalty on blackout or bankruptcy.
  - `terminated` on blackout or bankruptcy.
  - `truncated` when `time >= episode_horizon`.
  - `info` is the `MicrogridSystem.step` output plus `balance` (money), `termination_reason`, `termination_penalty` and `reward_components`; `info["reward"]` includes the termination penalty.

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
    - soc_centering_penalty
    - balance_reserve_penalty
    - battery_reserve_penalty
)
~~~

- `grid_financial_delta = export_revenue - import_cost`
- `curtailment_penalty`: cost of wasted renewable energy, scaled by price.
- `battery_degradation_penalty`: `abs(p_battery) * rate`
- `grid_exchange_penalty`: `abs(p_grid) * rate` (incentivizes islanding)
- `action_variation_penalty`: penalizes large changes from one action to the next to encourage smooth policies.
- `soc_centering_penalty`: mean squared distance of each battery's SOC from the middle of `[min_discharge_soc, full_soc_threshold]`, normalized by half that range, times its rate.
- `balance_reserve_penalty`: shortfall of `projected_balance / initial_balance` below `balance_reserve_floor_ratio`, times its rate.
- `battery_reserve_penalty`: kWh each battery holds below a target SOC that rises with the supply gap (load not covered by available generation) and at night, times its rate.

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

Validates: `capacity_kwh > 0`, `efficiency in (0,1]`, `max_charge_kw >= 0`, `max_discharge_kw >= 0`, `init_soc in [0,1]`. Also requires `full_soc_threshold` and `min_discharge_soc` (no defaults).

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
  - `efficiency` is applied once on charge and once on discharge, so round-trip efficiency is `efficiency ** 2`.
- Returns: `{"power": actual_net_power, "soc": current_soc}`

### 3.3 Load

Base file: `app/src/env/components/load/base.py`

#### LoadComponent

File: `app/src/env/components/load/load.py`

- Uncontrollable. Demand is a function of hour of day (`ctx["time"] % 24`) plus Gaussian noise.
- Base load with morning, afternoon, and evening peaks, repeating every day.
- Returns: `{"power": demand_kW}`

### 3.4 External Data

Base file: `app/src/env/components/external/base.py`

#### PriceData

File: `app/src/env/components/external/pricing.py`

- Synthetic TOU-like price from hour of day (`ctx["time"] % 24`) with a daily evening peak, plus Gaussian noise and a price floor.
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
  - **Bankruptcy hard constraint**: `balance - price * P_grid >= 0`, with `P_grid` signed and `balance = obs["balance"] * initial_balance` (the observation holds `balance / initial_balance`).
  - **Objective**: minimise `price*P_grid + battery_degradation*|P_batt| + grid_exchange*|P_grid| - stored_energy_bonus_rate*sum(eff*charge - discharge/eff)`. The last term rewards stored energy.
  - **Fallback**: if the LP is infeasible (supply deficit or unaffordable import), not optimal, or Gurobi raises, a heuristic is returned instead: all generation at intensity 1, all batteries at max discharge, grid import `min(max_import, balance / price)`. The reason is surfaced as a one-step temporary note in the renderer.
- The EMS wrapper is fully **adaptive**: it inspects the observation dict and `component_types` to discover any number of generators, batteries, or loads at runtime.

---

## 4. Configuration and Factory Pipeline

### Registry

File: `app/src/config/component_registry.py`

- `COMPONENT_REGISTRY` maps type keys (`solar`, `wind`, `battery`, `load`, `price`, `weather`) to classes; `COMPONENT_TYPE_MAP` maps them to kinds (`generation`, `storage`, `load`, `external`).
- `EMS_REGISTRY` and `ATTACKER_REGISTRY` map EMS and attacker type keys to classes.

### YAML spec

File: `app/src/config/components.yml` (the source of truth; the example below is abridged).

~~~yaml
attacker:
  enabled: true
  type: rl                  # or noise
  enabled_surfaces: [observation]
  model_path: models/<run>_attacker_final.zip
  vec_normalize_path: models/<run>_attacker_final_vecnormalize.pkl
  k_history: ...
  max_delta: ...

ems:
  type: rl                  # or deterministic
  config:
    model_path: models/<run>_victim_final.zip
    vec_normalize_path: models/<run>_victim_final_vecnormalize.pkl
    env_training: False
    norm_reward: False

solver:
  type: myopic_lp           # strategy for deterministic EMS

components:
  solar_1: {type: solar, config: {capacity_kw: ...}}
  battery_1:
    type: battery
    config: {capacity_kwh: ..., init_soc: ..., max_charge_kw: ..., max_discharge_kw: ..., efficiency: ..., full_soc_threshold: ..., min_discharge_soc: ...}
  load_1: {type: load, config: {}}
  price: {type: price, config: {}}
  weather: {type: weather, config: {}}

grid: {max_import_kw: ..., max_export_kw: ..., initial_balance: ...}

penalties: {...}            # every key in the table below
~~~

### Build process

File: `app/src/utils/component_factory.py`

- `build_components(config)`: resolves class via registry (or a `class_path` entry), instantiates every component.
- `build_system(config, *, attacker=...)`: creates `MicrogridSystem` with components, penalties, grid limits, and the attacker from the `attacker` block (pass `attacker=None` for a clean system).
- `build_env(config, render_mode=None, *, attacker=...)`: creates `MicrogridEnv` with grid limits and `initial_balance` from the `grid` block; `episode_horizon` and `obs_history` keep their constructor defaults.
- `build_ems(config)`: creates `RLEMS` or `DeterministicEMS` based on YAML. `RLEMS` must be bound with `ems.bind_env(env)` before `decide()`. For deterministic mode it reads the top-level `solver` block and passes penalties plus `grid.initial_balance` (as `penalties["initial_balance"]`).

### Penalty configuration keys

These keys live under the `penalties:` block in `app/src/config/components.yml`.

| Key | Purpose |
| --- | --- |
| `blackout_penalty_per_kwh` | Termination penalty per kWh of unmet demand. |
| `bankruptcy_penalty_per_kwh` | Termination penalty per unit of negative balance (money). |
| `action_variation_penalty_per_unit` | Penalizes the mean normalized change between consecutive actions. |
| `curtailment_penalty_per_kwh` | Penalizes curtailed generation. |
| `curtailment_price_reference` | Price above which the curtailment penalty grows. |
| `curtailment_price_sensitivity` | Controls how much the curtailment penalty grows when price is above the reference. |
| `battery_degradation_penalty_per_kwh` | Penalizes battery throughput. Also used in the LP objective. |
| `grid_exchange_penalty_per_kwh` | Penalizes grid import and export. Also used in the LP objective. |
| `soc_centering_penalty_per_unit` | Penalizes battery SOC far from the middle of its usable range. |
| `balance_reserve_floor_ratio` | Balance floor, as a fraction of `initial_balance`. |
| `balance_reserve_penalty_per_unit` | Penalizes projected balance below the balance floor. |
| `battery_reserve_penalty_per_kwh` | Penalizes stored energy below the battery reserve target. |
| `battery_reserve_floor_ratio` | Base battery reserve target, as a fraction of the usable SOC range. |
| `battery_reserve_gap_sensitivity` | Raises the reserve target with the supply gap. |
| `battery_reserve_night_boost` | Raises the reserve target at night. |

---

## 5. Data Flow at Each Step

1. `MicrogridEnv.step(action)` increments `time`.
2. Action dict is forwarded to `MicrogridSystem.step(ctx, action, previous_action)`.
3. Attacker mutates action (optional).
4. External components step → weather/price injected into `ctx`.
5. Physical components step with EMS setpoints → raw results.
6. Attacker mutates results (optional).
7. Aggregates computed: `p_gen`, `p_load`, `p_battery`, `available_generation_power`.
8. Grid setpoint extracted from action and clamped; imbalance resolved.
9. Curtailment or blackout applied.
10. Financial accounting: import cost, export revenue, penalties.
11. Observation built from all component outputs; a system-scope attacker mutates it (optional).
12. Reward computed from financials and penalties.
13. Env adds `grid_financial_delta` to `balance`, then checks termination (blackout / bankruptcy).
14. Env adds global keys (`time_of_day_sin/cos`, `episode_progress`, `balance / initial_balance`, `reward_history`, grid limits, `action_history`); an env-scope attacker (`RLAttacker`) mutates the observation here.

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
- **Alarms:** Curtailment pulses amber; blackout triggers red flash and auto-pause; bankruptcy triggers gold flash and auto-pause.

---

## 7. End-to-End Usage

### Minimal manual assembly

~~~python
from app.src.config.component_registry import load_config
from app.src.env.microgrid import MicrogridEnv
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.load import LoadComponent
from app.src.utils.component_factory import build_penalties

components = {
    "solar_1": SolarProduction("solar_1", {"capacity_kw": 80}),
    "battery_1": Battery("battery_1", {
        "capacity_kwh": 120,
        "init_soc": 0.5,
        "max_charge_kw": 20,
        "max_discharge_kw": 20,
        "efficiency": 0.95,
        "full_soc_threshold": 0.999,
        "min_discharge_soc": 0.2,
    }),
    "load_1": LoadComponent("load_1", {}),
    "price": PriceData("price", {}),
    "weather": WeatherData("weather", {}),  # solar and wind read ctx["weather"]
}

system = MicrogridSystem(
    components=components,
    penalties=build_penalties(load_config()),  # step() reads every penalty key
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
env = build_env(config, render_mode="human")  # pass attacker=None for a clean env

obs, _ = env.reset(seed=123)
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
~~~

---

## 8. Writing New Components

1. Subclass the base class for the component's kind (`BaseGenerationComponent`, `BaseESSComponent`, `BaseLoadComponent`, `BaseExternalDataComponent`) and implement `step(ctx, setpoints) -> dict`. Only `generation`, `storage` and `load` power enters the bus balance.
2. Respect power sign convention.
3. Return a stable output schema (at least `power`; generation also returns `available_power`, storage also `soc`).
4. Declare `observation_spec` as a `ClassVar[dict[str, tuple[float, float]]]` with the bounds of each observed key.
5. Register the type key in `COMPONENT_REGISTRY` and `COMPONENT_TYPE_MAP`.
6. Add config entry in `components.yml`.
7. Add tests.

### Template

~~~python
from typing import ClassVar

from app.src.env.components.load.base import BaseLoadComponent


class MyLoad(BaseLoadComponent):

    observation_spec: ClassVar[dict[str, tuple[float, float]]] = {"power": (0, 1e4)}

    def __init__(self, name: str, config=None):
        super().__init__(name, config=config)

    def step(self, ctx: dict, setpoints: dict) -> dict:
        power = 0.0  # follow sign convention
        return {"power": power}
~~~

---

## 9. Testing

Tests live in `app/tests/`. Run all:

~~~bash
uv run pytest -q
~~~

---

## 10. Known Behavioral Notes

- `grid_power` in info is the bus requirement clamped to the grid limits, whatever the EMS's `grid.p_set` is.
- **Blackout** (supply < demand) terminates the episode immediately. The penalty is computed system-side and applied env-side.
- **Bankruptcy** (balance < 0) also terminates immediately with a penalty proportional to the shortfall.
- Battery discharge is physically blocked when `SOC <= min_discharge_soc`, even if the EMS requests it.
- Generation curtailment occurs when `gen + battery - load` exceeds `max_export`, where `battery` is the realized power for the battery's own setpoint. It is capped at the actual generation; battery surplus beyond the export limit is neither curtailed nor recorded, and the power balance does not close on that step.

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
- `app/tests/`
