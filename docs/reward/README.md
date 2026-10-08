The project compares a probabilistic adversarial RL setup against a
deterministic OR-solver EMS under cyber-physical attacks. The reward therefore
does more than optimize short-term cost:

- It rewards useful grid trading.
- It penalizes blackouts and bankruptcy strongly.
- It discourages wasting renewable energy.
- It discourages rough control actions.
- It keeps batteries away from risky low-reserve states.
- It scores both controllers the same way. Only the RL agent is trained on it. The OR baseline (myopic LP, `app/src/solver/myopic_lp.py`) minimizes its own one-step cost: grid cost, battery degradation, grid exchange and a stored-energy bonus, under a no-bankruptcy constraint.


# Reward Function

The environment uses one-hour steps, so kW power values are treated like kWh
energy values for one step.

## Main Idea

The controller is rewarded for making money from grid exchange and penalized
for unsafe, wasteful, or unstable behavior.

In simplified form:

```text
base_reward =
    grid_financial_delta
    - curtailment_penalty
    - battery_degradation_penalty
    - grid_exchange_penalty
    - action_variation_penalty
    - soc_centering_penalty
    - balance_reserve_penalty
    - battery_reserve_penalty
```

Then the final environment reward is:

```text
env_reward = base_reward - termination_penalty
```

## Positive Term

### Grid Financial Delta

`grid_financial_delta` is the net money gained or lost from the grid:

```text
import_cost = imported_kwh * price
export_revenue = exported_kwh * price
grid_financial_delta = export_revenue - import_cost
```

Positive values mean the microgrid earned money by exporting more than it
spent importing. Negative values mean it bought more energy than it sold.

## Core Penalties

### Curtailment Penalty

Curtailment is the surplus left after the grid export limit is reached, capped at the generation actually produced this step (available power times the EMS intensity). Generation the EMS turns down with an intensity below 1 is not counted, and surplus from battery discharge is not counted.

```text
price_multiplier =
    1 + curtailment_price_sensitivity
        * max(0, price / curtailment_price_reference - 1)

curtailment_penalty =
    curtailed_kwh * curtailment_penalty_per_kwh * price_multiplier
```

This makes wasted renewable energy more expensive when the market price is
high. The intention is to encourage the EMS to use, store, or export renewable
power instead of wasting it.

### Battery Degradation Penalty

Battery degradation penalizes heavy battery use:

```text
battery_degradation_penalty =
    abs(total_battery_power) * battery_degradation_penalty_per_kwh
```

This discourages unnecessary charge/discharge cycling. `total_battery_power` is the net signed sum over all batteries, so one battery charging while another discharges is not penalized.


### Grid Exchange Penalty

Grid exchange penalty discourages excessive dependence on the external grid:

```text
grid_exchange_penalty =
    abs(grid_power) * grid_exchange_penalty_per_kwh
```

This encourages local self-consumption and more stable island-like behavior.

### Action Variation Penalty

Action variation penalizes abrupt changes between the current EMS action and
the previous EMS action.

Each action value is normalized by its physical range, then the mean absolute
change is penalized:

```text
action_variation_penalty =
    action_variation_penalty_per_unit
    * mean(abs(current_action - previous_action) / action_range)
```

This encourages smoother control and avoids unrealistic switching.

## Dense Stability Penalties

Dense penalties are extra penalties added every step to make learning and
comparison more stable. They are computed by `compute_dense_penalties()`.

### SOC Centering Penalty

This penalty encourages batteries to stay near the middle of their usable SOC
range instead of staying too close to empty or full.

For each battery:

```text
usable_span = full_soc_threshold - min_discharge_soc
center_soc = min_discharge_soc + 0.5 * usable_span
normalized_deviation = abs(soc - center_soc) / (0.5 * usable_span)
```

The final penalty is:

```text
soc_centering_penalty =
    soc_centering_penalty_per_unit
    * mean(normalized_deviation^2 across batteries)
```

### Balance Reserve Penalty

This penalty discourages the EMS from running the account balance too close to
zero.

```text
projected_balance = current_balance + grid_financial_delta
projected_ratio = projected_balance / initial_balance
reserve_shortfall = max(0, balance_reserve_floor_ratio - projected_ratio)

balance_reserve_penalty =
    reserve_shortfall * balance_reserve_penalty_per_unit
```

With the default initial balance of `1000.0`, this starts penalizing the
controller when projected balance falls below 20 percent of the initial
balance.

### Battery Reserve Penalty

This penalty encourages batteries to preserve enough reserve for risky periods,
especially when renewable supply is low or it is nighttime.

First, the environment estimates supply risk:

```text
supply_gap_ratio =
    max(0, load_demand - available_generation_power) / load_demand
```

This is clamped to `[0, 1]`.

Night is defined as:

```text
hour >= 18 or hour < 7
```

For each battery:

```text
usable_span = full_soc_threshold - min_discharge_soc
base_target = min_discharge_soc + battery_reserve_floor_ratio * usable_span

dynamic_target =
    base_target
    + usable_span
      * (battery_reserve_gap_sensitivity * supply_gap_ratio
         + battery_reserve_night_boost * night_factor)

target_soc = clamp(dynamic_target, min_discharge_soc, full_soc_threshold)
shortfall_kwh = max(0, target_soc - soc) * capacity_kwh
```

The penalty is:

```text
battery_reserve_penalty =
    sum(shortfall_kwh across batteries)
    * battery_reserve_penalty_per_kwh
```

## Termination Penalties

### Blackout

If unmet load remains after the grid import limit is reached, the environment
terminates the episode:

```text
blackout_penalty = blackout_kwh * blackout_penalty_per_kwh
```

### Bankruptcy

If the balance becomes negative, the episode terminates:

```text
bankruptcy_penalty =
    abs(balance) * bankruptcy_penalty_per_kwh
```