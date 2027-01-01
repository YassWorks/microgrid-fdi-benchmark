# Controllers

A controller (EMS) maps one observation to one action dict. All controllers implement `BaseEMS.decide(observation)` (`app/src/ems/base.py`) and see the plant only through the observation, which an attacker may have falsified.

Named controllers live under `controllers` in `config.yml` and are built with `build_ems(config, name)`.

## MPC (`type: mpc`)

`MPCEMS` (`app/src/ems/mpc.py`) plans the next 24 hours with a linear program every hour and applies the first hour's battery setpoints.

- Forecasts: built from the current observation with the component `forecast` methods. The first hour is the reading itself.
- Objective: the same hourly cost the simulator charges (energy, grid fee, battery wear, value of lost load), minus `terminal_value` $/kWh for the energy left in the batteries at the end of the horizon.
- Constraints: power balance, battery energy balance and limits, grid limits.
- Solver: HiGHS (`highspy`). The model is built once and only its bounds and costs change between hours.

Keyword arguments in `config.yml`: `horizon`, `terminal_value`, `robust_epsilon`, `import_margin_kw`, `persistence_scale`.

`mpc_misforecast` is the plain planner with half the true persistence in its forecasts. It shows how much of the planner's advantage comes from knowing the exact process parameters.

`mpc_headroom_10`, `mpc_headroom_20` and `mpc_headroom_30` are the plain planner with `import_margin_kw` at 10, 20 and 30 kW: it plans as if the import limit were that much lower. They are the simplest defense against false readings and the baseline the robust MPC has to beat. On the validation weeks, 20 kW had the lowest mean cost over no attack, noise and both biases at a 10% budget, and 30 kW at a 20% budget.

## Robust MPC (`robust_epsilon > 0`)

Same planner, plus a worst-case requirement: the battery plan must keep the import within its limit even if every reading is off by up to `robust_epsilon` in the bad direction (load higher, generation and battery charge lower). A shortfall against that requirement is priced at the value of lost load, discounted by 1% per hour of lead time so that the plan serves the current hour first.

- For the current hour this means: no falsification within the budget can cause unserved load, as long as the batteries can deliver the plan.
- If the plan cannot meet the requirement in the current hour, the missing power is added to the battery requests anyway. A battery delivers what it physically holds, so an attacker cannot hide stored energy by under-reporting the charge.
- The cost of the protection is a higher bill when nobody attacks.

## Rule (`type: rule`)

`SelfConsumptionEMS` (`app/src/ems/rule.py`) charges the batteries with the reported surplus of generation and discharges them to cover a reported deficit. It is a reference that shows how much the planners and the SAC policies gain over a rule without a model or training.

## RL (`type: rl`)

`RLEMS` (`app/src/ems/rl.py`) applies a trained SAC policy.

- Input: the flat observation vector, normalised with the statistics saved at training time.
- Output: one value in [-1, 1] per battery, scaled to its charge or discharge limit (`battery_action` in `app/src/rl/envs.py`). Generators stay at full intensity.
- The policy acts deterministically.

A saved policy is two files: `<path>.zip` (SAC model) and `<path>_vecnormalize.pkl` (normalisation statistics).

## Training an RL controller

```
uv run python -m app.scripts.train controller --out models/rl_s0 --seed 0 --timesteps 150000
```

- Training episodes last one week and start with a random charge in every battery.
- Settings are in `SAC_KWARGS` and `CONTROLLER_GAMMA` (`app/src/rl/train.py`).
- The training reward is the hour's cost relative to idle batteries. The idle cost does not depend on the battery actions, so subtracting it changes the noise and not the best policy.
- Every `--validate-every` steps the policy runs on fixed validation weeks (seeds 2000 to 2019), and `<out>_curve.csv` gets its mean cost in $ per day.
- Training runs on one CPU thread. Run several seeds in parallel, one process each.

## Adversarial training

Continue a trained controller under attack:

```
uv run python -m app.scripts.train controller --out models/rl_adv_s0 --seed 0 --timesteps 100000 \
    --init models/rl_s0 --epsilon 0.1 --attackers models/atk_rl_s0
```

Each episode draws one attacker from a pool (uniform noise, optimistic bias, pessimistic bias and every saved attacker passed with `--attackers`), or no attacker with probability `--clean-prob` (default 0.2). `--init` also needs the `<path>_replay.pkl` file that training writes next to the model.

## Adding a controller

Subclass `BaseEMS`, add a branch for its `type` in `build_ems` (`app/src/factory.py`) and give it a name under `controllers` in `config.yml`. It can then be trained against and evaluated by name.
