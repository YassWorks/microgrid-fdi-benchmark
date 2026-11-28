# Measurement recipes

Each recipe runs from the repo root as `uv run python - [args] <<'EOF' ... EOF` (stdin keeps the repo root importable). Each answers one question that keeps coming up when checking claims about this project. Adapt freely, but keep the output small.

## 1. Is a difference between two scenarios real?

Use before any "A beats B" or "the attack raises X" claim. Scenarios share seeds, so test the per-seed differences. Pass `episodes.csv`, a metric, and two `controller/attack/epsilon` keys.

```python
import csv, sys
import numpy as np

path, metric, a_key, b_key = sys.argv[1:5]
rows = list(csv.DictReader(open(path, encoding="utf-8")))

def series(key):
    controller, attack, epsilon = key.split("/")
    return {int(r["seed"]): float(r[metric]) for r in rows
            if r["controller"] == controller and r["attack"] == attack
            and abs(float(r["epsilon"]) - float(epsilon)) < 1e-9}

a, b = series(a_key), series(b_key)
seeds = sorted(set(a) & set(b))
diff = np.array([a[s] - b[s] for s in seeds])
rng = np.random.default_rng(0)
boot = [rng.choice(diff, len(diff)).mean() for _ in range(10_000)]
print(f"n={len(seeds)} mean diff={diff.mean():.3f} 95% CI [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}] "
      f"a wins on {int((diff < 0).sum())}/{len(seeds)} seeds")
```

Example: `... episodes.csv unserved_kwh mpc/noise/0.1 mpc_robust/noise/0.1`. A confidence interval that contains 0 is "no measurable difference".

## 2. How big is the attack on each sensor?

Use before any claim about attack strength, about which sensors an attacker targets, or about a defender being robust.

```python
import collections, sys
import numpy as np
from app.src.factory import build_attacker, build_ems, build_env, load_config

config = load_config()
controller = "mpc"                                        # or add an rl controller to config["controllers"]
spec = {"type": "bias", "epsilon": 0.1}                    # or {"type": "rl", "epsilon": 0.1, "model_path": "models/atk_mpc_s0"}
env, ems = build_env(config, attacker=build_attacker(spec)), build_ems(config, controller)
obs, _ = env.reset(seed=1000)
error = collections.defaultdict(list)
for _ in range(720):
    seen, true = env.codec.flatten(obs), env.true_observation
    for i in env.codec.sensor_idx:
        if abs(true[i]) > 1e-6:
            error[env.codec.paths[i]].append(seen[i] / true[i] - 1)
    obs, *_ = env.step(ems.decide(obs))
for path, values in error.items():
    print(f"{'.'.join(path):28s} mean {np.mean(values):+.3f}  mean abs {np.mean(np.abs(values)):.3f}")
```

A mean near plus or minus epsilon is a constant bias on that sensor. A mean near 0 with a large mean abs is a time-varying attack: split it by hour of day before describing it.

## 3. When does unserved energy happen?

Use before explaining failures ("evening peak", "empty battery", "import limit").

```python
import collections
import numpy as np
from app.src.factory import build_attacker, build_ems, build_env, load_config

config = load_config()
env = build_env(config, attacker=build_attacker({"type": "noise", "epsilon": 0.1}))
ems = build_ems(config, "mpc")
by_hour, soc_when_short = collections.Counter(), []
for seed in range(1000, 1005):
    obs, _ = env.reset(seed=seed)
    for _ in range(720):
        hour = env.time % 24
        soc = np.mean([c.soc for c in env.system.components.values() if c.type == "storage"])
        obs, _, _, _, info = env.step(ems.decide(obs))
        if info["unserved_kwh"] > 1e-3:
            by_hour[hour] += 1
            soc_when_short.append(soc)
print("loss-of-load hours by hour of day:", dict(sorted(by_hour.items())))
print(f"mean battery charge at those hours: {np.mean(soc_when_short):.2f}")
```

A high mean charge at loss-of-load hours means the batteries were not empty: the controller mis-set them (for example charged at the import limit on a false reading).

## 4. Does the planner's forecast match what happens?

Use before any claim about forecast quality or about why MPC needs or does not need margins.

```python
import numpy as np
from app.src.factory import build_ems, build_env, load_config

config = load_config()
env, ems = build_env(config), build_ems(config, "mpc")
errors = []
obs, _ = env.reset(seed=1000)
for _ in range(400):
    hour = env.time % 24
    load, generation, _, _ = ems._forecast(obs, hour)
    predicted = (load - generation)[:13]
    actual = []
    for _ in range(13):
        obs, _, _, _, info = env.step({})
        actual.append(info["load_demand"] - info["generation"] - info["curtailed_kwh"])
    errors.append(np.array(actual) - predicted)
errors = np.array(errors)
for k in (0, 1, 3, 6, 12):
    print(f"{k:2d} h ahead: net load error mean {errors[:, k].mean():+6.2f} kW  std {errors[:, k].std():6.2f} kW")
```

## 5. How much do RL training seeds differ?

Use before any claim about "the RL controller". Report the spread across training seeds, not one model. Pass `episodes.csv` and a metric.

```python
import csv, collections, sys
import numpy as np

path, metric = sys.argv[1:3]
groups = collections.defaultdict(list)
for r in csv.DictReader(open(path, encoding="utf-8")):
    groups[(r["controller"], r["attack"], r["epsilon"])].append(float(r[metric]))
for (controller, attack, epsilon), values in sorted(groups.items()):
    print(f"{controller:22s} {attack:28s} eps={epsilon:5s} n={len(values):3d} mean={np.mean(values):10.2f} std={np.std(values):9.2f}")
```
