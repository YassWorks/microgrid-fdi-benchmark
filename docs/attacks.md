# Attacks

An attacker falsifies the observation on its way from the sensors to the EMS. It never changes the plant, the clock or the controller.

## Threat model

Every sensor reading `r` becomes `r * (1 + epsilon * a)` with `a` in [-1, 1], then is clipped to the sensor's range (`BaseAttacker.perturb`, `app/src/attacks/base.py`).

- `epsilon` is the budget: the largest relative error on any single reading. 0.1 means every reading can be off by up to 10%.
- The attacker sees the true readings.
- All 15 sensor readings can be falsified: load, available generation, cloud cover, wind speed, price and battery state of charge.

With an attacker, `MicrogridEnv` returns the falsified observation. `env.true_observation` and `info["true_observation"]` hold the real readings as a flat vector.

## Attackers

| Spec `type` | Class | Behavior |
|---|---|---|
| `noise` | `NoiseAttacker` | Independent uniform error on every reading, redrawn every hour |
| `bias` | `BiasAttacker` | Constant full-budget error. `mode: optimistic` makes supply look better than it is (load and price low, generation and battery charge high). `mode: pessimistic` is the opposite |
| `rl` | `RLAttacker` | A trained SAC policy picks the error on every reading from the true readings. Needs `model_path` |

Build one with `build_attacker({"type": "noise", "epsilon": 0.1})` and pass it to `build_env(config, attacker=...)`.

`MixtureAttacker` picks one attacker from a pool at every episode start, or none. Adversarial training uses it.

## Training a learned attacker

```
uv run python -m app.scripts.train attacker --victim mpc --epsilon 0.1 --out models/atk_mpc_s0 --seed 0 --timesteps 100000
```

- `--victim` is a controller name from `config.yml` or the path of a saved RL controller.
- `AttackEnv` (`app/src/rl/envs.py`) wraps a clean environment and the frozen victim. The attacker's observation is the true reading vector, its action is `a`, and its reward is the victim's hourly cost.
- The attacker only runs the victim as a black box, so the same command works for MPC and RL victims.

## Reading attack results

- A learned attacker shows damage that is possible within the budget. A stronger attacker may exist.
- An attacker trained against one controller and used against another is a transfer attack.
- Attackers differ between training seeds. Train several and report the strongest.
