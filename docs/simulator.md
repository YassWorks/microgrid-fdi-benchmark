# Simulator

`MicrogridEnv` (`app/src/env/microgrid.py`) is a Gymnasium environment for hourly microgrid dispatch. One step is one hour. One episode is `episode_horizon` hours (720 in `config.yml`, 30 days). Episodes never end early.

## The microgrid

Everything sits on one bus. The default system in `config.yml`:

| Device | Size |
|---|---|
| 2 PV plants | 100 kW and 150 kW |
| 3 wind turbines | 60 kW each |
| 4 loads | about 144 kW combined at the daily peak |
| 3 batteries | 150 kWh / 75 kW, 250 kWh / 125 kW, 200 kWh / 50 kW |
| Grid connection | 100 kW import limit, 100 kW export limit |

## One hour

1. The EMS gets the observation: the readings for the hour about to be dispatched.
2. The EMS returns setpoints: `intensity` in [0, 1] per generator (default 1) and `p_set` in kW per battery (positive discharges, negative charges, default 0).
3. `MicrogridSystem.step` (`app/src/env/composite/microgrid_system.py`) applies them and closes the power balance with the grid:
    - `grid_need = load - generation - battery`
    - The grid imports or exports `grid_need`, clipped to its limits.
    - A deficit above the import limit is unserved load.
    - A local protection (`grid.charge_interlock`, on by default) first reduces battery charging, in proportion to each battery's charging power, by as much as the deficit above the import limit. Only what is left is unserved. It never makes a battery discharge. With `false`, batteries keep charging while load is shed. The step `info` holds the reduction as `interlock_kwh`.
    - An optional backup (`grid.backup_discharge`, off by default) then discharges the batteries, one after the other, to cover what is still missing. The paper uses it only as an extra check on the final models. The step `info` holds the added power as `backup_kwh`.
    - A surplus above the export limit is curtailed from generation. Surplus that curtailment cannot absorb (battery discharge with nowhere to go) is spilled.
4. Weather, load and price move to the next hour.

Sign convention: generation and load are positive, battery power is positive when discharging, grid power is positive when importing.

## Cost and reward

Hourly cost in $:

```
cost = price * grid_power                 (energy bought, minus energy sold)
     + grid_fee * |grid_power|            (0.015 $/kWh)
     + battery_wear * sum |battery_power| (0.04 $/kWh)
     + value_of_lost_load * unserved      (10 $/kWh)
```

The reward is `-cost`. The step `info` also holds `operating_cost` (the first three terms), `unserved_kwh`, `curtailed_kwh`, `spilled_kwh`, `grid_power` and the per-component results.

## Weather, load and price

Each quantity is a daily pattern plus a deviation that persists from hour to hour (an AR(1) process with correlation `rho` and stationary standard deviation `sigma`), so the current reading says something about the next hours.

| Quantity | Pattern | Deviation |
|---|---|---|
| Load (each) | 20 kW base with peaks at 08:00, 14:00 and 19:00 | multiplicative, rho 0.8, sigma 8% |
| Cloud cover | mean 0.3 | additive, rho 0.9, sigma 0.2, clipped to [0, 1] |
| Wind speed | mean 8 m/s | additive, rho 0.9, sigma 2 m/s, clipped to [0, 20] |
| Price | 0.20 $/kWh, 0.40 from 18:00 to 23:00 | additive, rho 0.7, sigma 0.04, floor 0.05 |

- PV output: `capacity * max(0, sin(pi * (hour - 6) / 12)) * (1 - cloud_cover)`.
- Wind output: `capacity * min(1, (wind_speed / 12)^3)`.
- Battery: charging stores `power * efficiency`, discharging draws `power / efficiency` (efficiency 0.95). The state of charge stays between 0.2 and 0.999.

Every component can also forecast itself from a reading (`forecast` methods): the deviation implied by the reading decays towards the pattern at rate `rho` per hour. The MPC controller uses these.

## Observation

A nested dict of readings, each a float32 array of shape (1,):

- `hour_sin`, `hour_cos`: the clock.
- `load_*`: `power` in kW.
- `solar_*`, `wind_*`: `available_power` in kW.
- `weather`: `cloud_cover`, `wind_speed`.
- `price`: `price` in $/kWh.
- `battery_*`: `soc`.

`ObsCodec` (`app/src/env/obs_codec.py`) maps this dict to a flat vector and back, in sorted key order. RL controllers and attackers use the vector.

## Seeds

`env.reset(seed=s)` fixes weather, load and price for the whole episode. They do not depend on the actions or on the attacker, so two runs with the same seed face the same conditions.

## Live view

`uv run python -m app.main` opens a window with the controller and attacker named under `live` in `config.yml`.

- **Bus**: the wide bar. Its upper strip shows what feeds the bus and its lower strip what draws from it, on one kW scale. Both strips end at the same place. When supply falls short, the missing part of the upper strip is hatched red and the lower strip shows what was needed. Charging that the protection of the plant stopped is hatched green past the end of the lower strip.
- **Feeders**: one band per device, as wide as its power, with arrows in the direction of the flow. A paler band behind it shows a request that the device could not follow. Curtailment at the export limit is decided for the generation as a whole, so the view shares it between the generators in proportion to their power.
- **What the controller sees**: totals of the real readings and of the ones the controller based this hour on. "Falsified by up to" is the largest relative error on a single sensor.
- **Hour**: the start of the dispatched hour. All flows, prices and costs belong to it. The sensor readings are from its start, and the charge on the cards and in the history is from its end.
- **Operating cost so far** leaves out the penalty for shed load, as in the paper.

| Control | Key |
|---|---|
| Pause or play | Space |
| Next hour | Right arrow |
| Speed, from 0.25x to unlimited | 1 to 6 |
| Pause when load is shed (on by default) | S |
| Dark or light theme | T |

The window can be resized. On upright screens the panels stack under the diagram and use the full height. Windows that are too small leave out the panels that don't fit. When the cards get too narrow the devices of a kind are merged into one card. Hovering a device, a strip or the history shows the exact values.

`MicrogridEnv(render_mode="rgb_array")` gives the same picture as an array from `env.render()`, without a window.

## Adding a component

1. Subclass `BaseComponent` (`app/src/env/components/base.py`): implement `reset`, `advance`, `observe` and `step`, and list the readings in `observation_spec`.
2. Register it in `COMPONENT_REGISTRY` (`app/src/factory.py`) and add it to `config.yml`.
3. Saved models fit one observation layout. Retrain them after adding or renaming a component.
