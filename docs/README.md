# Microgrid RL Changes Overview

This document summarizes the main changes made to improve the SAC policy and the microgrid environment.

## Why these changes were added

The previous setup could produce unstable actions, weak learning signals, and limited penalties for unsafe behavior. The new changes make the policy smoother, the reward more informative, and the environment easier to train against.

## Main changes

### 1. Action smoothing

An action smoothing wrapper was added to reduce sudden jumps between consecutive control decisions.

- Helps avoid oscillating battery, grid, and generation commands.
- Makes training and inference behavior consistent.

### 2. Reward shaping

The reward now includes a more contextual cost structure:

- `grid_financial_delta`: economic gain or loss from grid exchange.
- `contextual_curtailment_penalty`: penalty for wasted renewable energy, increased when curtailment happens during expensive periods.
- `battery_degradation_penalty`: discourages unnecessary battery cycling.
- `grid_exchange_penalty`: discourages frequent reliance on the grid.

### 3. Safety penalties

Two strong penalties were added to protect the system from dangerous states:

- `blackout_penalty_per_kwh`: very large penalty for unmet demand.
- `bankruptcy_penalty_per_kwh`: penalty when the financial balance becomes negative.

### 4. Stability penalty

An action variation penalty was added in the environment:

- `action_variation_penalty_per_unit`: penalizes large changes from one action to the next.
- This encourages smoother policies and fewer abrupt decisions.

## Reward configuration keys

These keys are defined in `app/src/config/components.yml`.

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

## How the curtailment penalty works

The curtailment penalty becomes stronger when electricity price is above the reference value.

In simple terms:

- low price → normal curtailment penalty
- high price → stronger curtailment penalty

This teaches the SAC policy to preserve renewable energy when it is economically valuable.


## Validation

The following checks were run successfully:

- action smoothing wrapper tests
- reward shaping tests
- microgrid environment flow tests

## Expected effect

After retraining, the policy should:

- act more smoothly,
- avoid unnecessary battery swings,
- reduce renewable curtailment when prices are high,
- respect safety constraints more reliably.

