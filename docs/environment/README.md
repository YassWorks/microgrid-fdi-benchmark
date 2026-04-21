# Microgrid Simulation Environment

This document is the implementation-level reference for the microgrid simulation environment under app/src/env.
It is written to support three use cases:

- Running and integrating the environment in RL/control experiments.
- Extending the environment with new components, reward functions, and attacks.
- Maintaining the codebase with clear contracts, invariants, and data flow assumptions.

## 1) System Overview

The simulation stack has three layers:

- Environment API layer: `MicrogridEnv` wraps the simulator with Gymnasium-compatible `reset` and `step`.
- System orchestration layer: `MicrogridSystem` executes all components, applies optional attacks, computes power flows, and emits aggregate metrics.
- Component layer: typed components (generation, storage, load, grid, external, EMS) implement `step(ctx) -> dict`.

Execution is synchronous and single-step. At each step:

1. Context is built (`time`, RNG, actions).
2. Every component is stepped once.
3. Optional attacker mutates results.
4. Producer-consumer flows are greedily matched.
5. Global totals and supply_demand_gap are computed.

## 2) Core Classes and Contracts

### `BaseComponent`

File: `app/src/env/components/base.py`

- Shared interface for every component:
	- `reset(ctx)` lifecycle hook (default no-op).
	- `step(ctx) -> dict` mandatory behavior contract.
- Holds `name`, `type`, `config`.

### `MicrogridSystem`

File: `app/src/env/composite/microgrid_system.py`

- Constructor accepts:
	- `components: dict[str, BaseComponent-like]`
	- `attacker` object with `attack(results, components, ctx)` (optional)
- `reset(ctx)` propagates to all components.
- `step(ctx)` returns:

~~~python
{
		"results": dict[str, dict],
		"flows": list[dict],
		"total_generation": float,
		"total_load": float,
		"supply_demand_gap": float,
}
~~~

Power sign convention used by aggregation logic:

- Positive `power`: producer/exporting component.
- Negative `power`: consumer/importing component.

Aggregate definitions:

- `total_generation = sum(power_i for power_i > 0)`
- `total_load = sum(-power_i for power_i < 0)`
- `supply_demand_gap = total_generation - total_load`

### `MicrogridEnv`

File: `app/src/env/microgrid.py`

Implements Gymnasium `Env` with:

- `action_space = spaces.Dict({component_name: Box(-1, 1, shape=(1,), dtype=float32)})`
- `observation_space = spaces.Dict({supply_demand_gap, total_generation, total_load})`
- `step(action)` returns `(obs, reward, done, truncated, info)`
	- `reward` comes from `get_simple_reward(out)`.
	- `done` when `time >= episode_horizon`.
	- `truncated` is always `False` currently.
	- `info` is full `MicrogridSystem.step` output.

Important detail: The environment currently exposes action dimensions for all components (including uncontrollable ones), because spaces are built from `system.components.keys()`.

### Reward

File: `app/src/env/evaluation/simple_reward.py`

Current reward is:

$$
r_t = -|\text{supply_demand_gap}_t|
$$

This penalizes net imsupply_demand_gap without explicit cost, emissions, or critical-load penalties.

## 3) Component Taxonomy and Runtime Behavior

## 3.1 Generation

Base file: `app/src/env/components/generation/base.py`

- `BaseGenerationComponent` stores:
	- `on` toggle state
	- `capacity_kw`
- Control helpers: `enable`, `disable`, `toggle`

Implemented components:

### SolarProduction

File: `app/src/env/components/generation/solar.py`

- Daylight profile:

$$
	ext{daylight}(t)=\max\left(0,\sin\left(\frac{(t-6)\pi}{12}\right)\right)
$$

- Output:

$$
P_{solar}=capacity\_kw \cdot daylight \cdot (1-cloud)
$$

- Reads `cloud` from context (default `0.0`).

### WindProduction

File: `app/src/env/components/generation/wind.py`

- Cubic curve with clipping:

$$
P_{wind}=capacity\_kw\cdot clip\left(\left(\frac{v}{12}\right)^3, 0, 1\right)
$$

- Reads `wind_speed` from context (or component config fallback).

### CHPProduction

File: `app/src/env/components/generation/chp.py`

- Action-scaled dispatch:

$$
P_{chp}=a_{chp}\cdot capacity\_kw
$$

- Reads action from `ctx["action"][name]`.
- Returns `clean=False`.

## 3.2 Storage

Base file: `app/src/env/components/storage/base.py`

- Validates configuration:
	- `capacity_kwh > 0`
	- `efficiency in (0, 1]`
	- `max_charge_kw >= 0`
	- `max_discharge_kw >= 0`
	- `init_soc in [0,1]`
- Exposes utility methods for clamping and timestep validation.

### Battery

File: `app/src/env/components/storage/battery.py`

Action semantics in `step`:

- `action > 0`: discharge, returned `power > 0`
- `action < 0`: charge, returned `power < 0`
- `action == 0`: idle

Physical model details:

- Charging uses efficiency on stored energy.
- Discharging uses efficiency on delivered output.
- Returned power is actual realized power after clipping by:
	- power limits
	- available capacity/headroom
	- SOC bounds

State reset:

- `reset` restores SOC to `config["init_soc"]` (default `0.5`).

## 3.3 Loads

Base file: `app/src/env/components/load/base.py`

- `BaseLoadComponent` carries `is_critical` property.

Implemented loads:

### CriticalLoadComponent

File: `app/src/env/components/load/critical_load.py`

- Synthetic demand with morning and evening peaks + Gaussian noise.
- Always returns negative `power` and `is_critical=True`.

### FlexibleLoadComponent

File: `app/src/env/components/load/flexible_load.py`

- Synthetic demand with afternoon peak + Gaussian noise.
- Always returns negative `power` and `is_critical=False`.

## 3.4 Grid

Base file: `app/src/env/components/grid/base.py`

### StateGrid

File: `app/src/env/components/grid/state_grid.py`

- Defines import/export capability:
	- `max_import_kw`
	- `max_export_kw`
- Provides helper methods:
	- `grid_generate(need)`
	- `grid_sink(power)`
- Current `step` is passive (`power=0.0`, connection metadata only).

## 3.5 External Data

Base file: `app/src/env/components/external/base.py`

### PriceData

File: `app/src/env/components/external/pricing.py`

- Synthetic TOU-like price with peak amplification around evening hours and random noise.
- Returns data in result dict, with `power=0.0`.

### WeatherData

File: `app/src/env/components/external/weather.py`

- Generates synthetic temperature, cloud cover, wind speed.
- Returns `cloud_cover` and `wind_speed` fields (plus temperature), with `power=0.0`.

## 3.6 EMS

Files:

- `app/src/env/components/ems/base.py`
- `app/src/env/components/ems/determinisitc_ems.py`

`DeterministicEMS` currently emits metadata only (`power=0.0`) and no direct dispatch logic.

## 4) Configuration and Factory Pipeline

### Registry

File: `app/src/config/component_registery.py`

- Maps logical type keys (`solar`, `battery`, `critical_load`, etc.) to classes.

### YAML spec

File: `app/src/config/components.yml`

Schema pattern:

~~~yaml
components:
	component_name:
		type: solar                # or class_path
		controllable: false
		action: 0.0                # optional; used if controllable
		config:
			capacity_kw: 100
~~~

### Build process

File: `app/src/utils/component_factory.py`

- `build_components_and_action(config)`:
	- resolves class via explicit `class_path` or type registry
	- instantiates every component with `(name, config)`
	- collects initial action vectors for controllable components as `np.float32` arrays

## 5) Data Flow and Step Semantics

At each environment step:

1. `MicrogridEnv.step` increments `time`.
2. Action arrays are converted to scalar floats.
3. Context is created:

~~~python
ctx = {
		"time": self.time,
		"rng": self.np_random,
		"action": action_dict,
}
~~~

4. `MicrogridSystem.step(ctx)` gathers per-component outputs.
5. Optional attacker mutates outputs.
6. Flows are computed by greedily matching producer and consumer pools.
7. Aggregates are computed and transformed into observation + reward.

### Flow matching algorithm

`_compute_flows` uses a simple greedy bipartite matching by iteration order:

- Build `producers[name] = positive_power`
- Build `consumers[name] = abs(negative_power)`
- For each producer and consumer pair:
	- `flow = min(producer_remaining, consumer_remaining)`
	- append flow if positive
	- decrement residuals

This is deterministic for fixed dict iteration order, and intentionally simple for interpretability.

## 6) Mermaid Class Diagram

~~~mermaid
classDiagram
		class BaseComponent {
				+str name
				+str type
				+dict config
				+reset(ctx)
				+step(ctx) dict
		}

		class BaseGenerationComponent {
				+bool on
				+float capacity_kw
				+toggle()
				+enable()
				+disable()
		}
		class BaseSolarGenerationComponent
		class BaseWindGenerationComponent
		class BaseCHPGenerationComponent
		class SolarProduction
		class WindProduction
		class CHPProduction

		class BaseLoadComponent {
				+bool is_critical
		}
		class CriticalLoadComponent
		class FlexibleLoadComponent

		class BaseESSComponent {
				+float capacity_kwh
				+float soc
				+float efficiency
				+float max_charge_kw
				+float max_discharge_kw
				+charge(requested_kw, dt_hours) float
				+discharge(requested_kw, dt_hours) float
				+soc_kwh() float
		}
		class Battery

		class BaseMainGridComponent
		class StateGrid {
				+float max_import_kw
				+float max_export_kw
				+grid_generate(need) float
				+grid_sink(power) float
		}

		class BaseExternalDataComponent
		class BasePriceDataComponent
		class BaseWeatherDataComponent
		class PriceData
		class WeatherData

		class BaseEMSComponent
		class DeterministicEMS

		class MicrogridSystem {
				+dict components
				+attacker
				+reset(ctx)
				+step(ctx) dict
				-_compute_flows(results) list
		}

		class MicrogridEnv {
				+MicrogridSystem system
				+int episode_horizon
				+int time
				+action_space
				+observation_space
				+reset(seed, options)
				+step(action)
				-_ctx(action) dict
				-_obs(out) dict
		}

		class RewardFunction {
				+get_simple_reward(out) float
		}

		BaseComponent <|-- BaseGenerationComponent
		BaseGenerationComponent <|-- BaseSolarGenerationComponent
		BaseGenerationComponent <|-- BaseWindGenerationComponent
		BaseGenerationComponent <|-- BaseCHPGenerationComponent
		BaseSolarGenerationComponent <|-- SolarProduction
		BaseWindGenerationComponent <|-- WindProduction
		BaseCHPGenerationComponent <|-- CHPProduction

		BaseComponent <|-- BaseLoadComponent
		BaseLoadComponent <|-- CriticalLoadComponent
		BaseLoadComponent <|-- FlexibleLoadComponent

		BaseComponent <|-- BaseESSComponent
		BaseESSComponent <|-- Battery

		BaseComponent <|-- BaseMainGridComponent
		BaseMainGridComponent <|-- StateGrid

		BaseComponent <|-- BaseExternalDataComponent
		BaseExternalDataComponent <|-- BasePriceDataComponent
		BaseExternalDataComponent <|-- BaseWeatherDataComponent
		BasePriceDataComponent <|-- PriceData
		BaseWeatherDataComponent <|-- WeatherData

		BaseComponent <|-- BaseEMSComponent
		BaseEMSComponent <|-- DeterministicEMS

		MicrogridSystem *-- BaseComponent : manages
		MicrogridEnv *-- MicrogridSystem : wraps
		MicrogridEnv ..> RewardFunction : uses
~~~

## 7) End-to-End Usage Examples

### Example A: Minimal manual assembly

~~~python
import numpy as np

from app.src.env.microgrid import MicrogridEnv
from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.storage.battery import Battery
from app.src.env.components.load.critical_load import CriticalLoadComponent

components = {
		"solar_1": SolarProduction("solar_1", {"capacity_kw": 80}),
		"battery_1": Battery(
				"battery_1",
				{
						"capacity_kwh": 120,
						"init_soc": 0.5,
						"max_charge_kw": 20,
						"max_discharge_kw": 20,
						"efficiency": 0.95,
				},
		),
		"load": CriticalLoadComponent("load", {}),
}

system = MicrogridSystem(components)
env = MicrogridEnv(system=system, episode_horizon=24)

obs, info = env.reset(seed=7)

action = {
		"solar_1": np.array([0.0], dtype=np.float32),
		"battery_1": np.array([0.3], dtype=np.float32),  # discharge
		"load": np.array([0.0], dtype=np.float32),
}

next_obs, reward, done, truncated, info = env.step(action)
print(next_obs, reward, done, truncated)
~~~

### Example B: Build from configuration

~~~python
import yaml

from app.src.env.composite.microgrid_system import MicrogridSystem
from app.src.env.microgrid import MicrogridEnv
from app.src.utils.component_factory import build_components_and_action

with open("app/src/config/components.yml", "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)

components, default_action = build_components_and_action(cfg)

system = MicrogridSystem(components)
env = MicrogridEnv(system, episode_horizon=100)

obs, _ = env.reset(seed=123)
obs, reward, done, truncated, info = env.step(default_action)
~~~

### Example C: Multi-step loop with random policy

~~~python
obs, _ = env.reset(seed=11)
episode_return = 0.0

for _ in range(env.episode_horizon):
		action = env.action_space.sample()
		obs, reward, done, truncated, info = env.step(action)
		episode_return += reward
		if done or truncated:
				break

print("return:", episode_return)
~~~

## 8) Writing New Components

To add a new component type safely:

1. Subclass the relevant base class and implement `step(ctx) -> dict`.
2. Ensure power sign convention is respected.
3. Return a stable output schema (at least `power` and `source`).
4. Register type in `COMPONENT_REGISTRY`.
5. Add config entry in `components.yml`.
6. Add tests.

### Template

~~~python
from app.src.env.components.base import BaseComponent


class MyComponent(BaseComponent):
		def __init__(self, name: str, config=None):
				super().__init__(name=name, type="custom", config=config)

		def step(self, ctx: dict) -> dict:
				action = ctx.get("action", {}).get(self.name, 0.0)
				power = float(action)  # follow sign convention
				return {
						"power": power,
						"source": self.name,
						"meta": "optional",
				}
~~~

## 9) Testing and Validation Guidance

Current tests:

- `app/tests/test_env.py`
	- validates Gymnasium compatibility (`check_env`)
	- checks reset/step signatures
	- validates horizon termination
- `app/tests/test_battery.py`
	- validates clipping, SOC transitions, timestep guardrails, and battery step sign behavior

Recommended additional tests for maintainability:

- Deterministic seeded trajectory snapshots for full system outputs.
- Flow allocation tests for order sensitivity and conservation.
- Integration tests where weather/price are consumed by policy or component logic.
- Attacker hook tests (mutation integrity, schema preservation).

## 10) Known Behavioral Notes

- Weather component outputs `cloud_cover`, while `SolarProduction` reads `cloud` from context.
	- If you want weather-driven solar behavior, inject `cloud` explicitly into context or align field naming.
- `StateGrid` currently does not automatically supply_demand_gap residual deficits/excess in `MicrogridSystem.step`; it behaves as a passive connection component by default.
- The reward function is intentionally minimal and may be insufficient for cost-aware or resilience-focused control objectives.

## 11) Internal References

Primary implementation files:

- `app/src/env/microgrid.py`
- `app/src/env/composite/microgrid_system.py`
- `app/src/env/components/base.py`
- `app/src/env/components/generation/base.py`
- `app/src/env/components/generation/solar.py`
- `app/src/env/components/generation/wind.py`
- `app/src/env/components/generation/chp.py`
- `app/src/env/components/storage/base.py`
- `app/src/env/components/storage/battery.py`
- `app/src/env/components/load/base.py`
- `app/src/env/components/load/critical_load.py`
- `app/src/env/components/load/flexible_load.py`
- `app/src/env/components/grid/base.py`
- `app/src/env/components/grid/state_grid.py`
- `app/src/env/components/external/base.py`
- `app/src/env/components/external/pricing.py`
- `app/src/env/components/external/weather.py`
- `app/src/env/components/ems/base.py`
- `app/src/env/components/ems/determinisitc_ems.py`
- `app/src/env/evaluation/simple_reward.py`
- `app/src/config/component_registery.py`
- `app/src/config/components.yml`
- `app/src/utils/component_factory.py`
- `app/tests/test_env.py`
- `app/tests/test_battery.py`

Additional domain reading list:

- `docs/resources.md`
