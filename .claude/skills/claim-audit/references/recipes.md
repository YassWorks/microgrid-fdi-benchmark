# Measurement recipes

Each recipe runs from the repo root as `uv run python - [args] <<'EOF' ... EOF` (stdin keeps the repo root importable). Each answers one question that keeps coming up when checking claims about this project. Adapt freely, but keep the output small.

## 1. How often does the OR baseline fall back to its heuristic?

Use before any claim about why the OR baseline fails. The fallback sets every battery to max discharge, so a high rate means the results describe the fallback, not the LP.

```python
import copy, collections, logging
logging.disable(logging.CRITICAL)
from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_env, build_ems

conf = copy.deepcopy(load_config())
conf["attacker"]["enabled"] = False          # set True to measure under attack
conf["ems"] = {"type": "deterministic"}
for seed in (0, 1, 2):
    env, ems = build_env(conf), build_ems(conf)
    obs, _ = env.reset(seed=seed)
    reasons, steps = collections.Counter(), 0
    while True:
        action = ems.decide(obs)
        reasons[action.pop("_ems_fallback_reason", "lp_ok")] += 1
        obs, _, done, trunc, info = env.step(action)
        steps += 1
        if done or trunc:
            break
    print(f"seed {seed}: steps={steps} end={info['termination_reason']} balance={info['balance']:.1f} {dict(reasons)}")
```

## 2. How big is the attack on each observation channel?

Use before any claim about attack strength or about a defender being robust. `max_delta` is in raw units, so its relative size differs a lot per channel.

```python
import collections, logging
import numpy as np
logging.disable(logging.CRITICAL)
from app.src.config.component_registry import load_config
from app.src.utils.component_factory import build_env, build_ems

conf = load_config()                          # set conf["ems"] = {"type": "deterministic"} for OR
env, ems = build_env(conf), build_ems(conf)
if hasattr(ems, "bind_env"):
    ems.bind_env(env)
attacker = env.system.attacker
true_abs, delta_abs = collections.defaultdict(list), collections.defaultdict(list)
original = attacker.attack_observation

def walk(a, b, path=()):
    if isinstance(a, dict):
        for k in a:
            walk(a[k], b[k], path + (k,))
    elif not np.array_equal(a, b):
        true_abs[path[-1]].append(float(np.mean(np.abs(a))))
        delta_abs[path[-1]].append(float(np.mean(np.abs(np.asarray(b) - np.asarray(a)))))

def recording(obs):
    attacked = original(obs)
    walk(obs, attacked)
    return attacked

attacker.attack_observation = recording
obs, _ = env.reset(seed=0)
if hasattr(ems, "reset"):
    ems.reset()
for _ in range(200):
    obs, _, done, trunc, _ = env.step(ems.decide(obs))
    if done or trunc:
        break
for key in sorted(delta_abs):
    t, d = np.mean(true_abs[key]), np.mean(delta_abs[key])
    print(f"{key:16s} |true|={t:9.3f} |delta|={d:7.4f} relative={d / max(t, 1e-9):6.1%}")
```

## 3. Do the daily profiles repeat every day?

Use before any claim about peaks, evenings, nights or time-of-day attacks.

```python
import numpy as np
from app.src.env.components.external.pricing import PriceData
from app.src.env.components.load.load import LoadComponent

price, load = PriceData("price", {}), LoadComponent("load", {})
for day in (0, 1, 5):
    for hour in (8, 14, 19):
        t = day * 24 + hour
        p = np.mean([price.step({"time": t, "rng": np.random.default_rng(s)}, {})["price"] for s in range(200)])
        l = np.mean([load.step({"time": t, "rng": np.random.default_rng(s)}, {})["power"] for s in range(200)])
        print(f"day {day} hour {hour:2d}: price {p:.3f}  load per unit {l:.1f} kW")
```

## 4. When do episodes end, per seed and scenario?

Use before explaining failures ("bad weather", "first night", "attack-induced"). If several controllers fail at the same step of the same seed, suspect the environment, not the controller. Pass an `*_episodes.csv` from an `eval-run` output.

```python
import csv, collections, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
by_seed = collections.defaultdict(dict)
for r in rows:
    steps, end = int(r["steps"]), r["termination_reason"]
    by_seed[r["seed"]][r["scenario"]] = f"{end}@d{(steps - 1) // 24 + 1}h{steps % 24:02d}" if end else "survived"
scenarios = sorted({r["scenario"] for r in rows})
print("seed  " + "  ".join(f"{s:>24s}" for s in scenarios))
for seed in sorted(by_seed, key=int):
    print(f"{seed:>4s}  " + "  ".join(f"{by_seed[seed].get(s, '-'):>24s}" for s in scenarios))
```

## 5. Is a survival difference real?

Wilson interval for k/n, and a two-sided Fisher exact test between two scenarios (stdlib only, scipy is not installed).

```python
import math

def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)

def fisher_two_sided(k1, n1, k2, n2):
    total_k, n = k1 + k2, n1 + n2
    def prob(a):
        return math.comb(n1, a) * math.comb(n2, total_k - a) / math.comb(n, total_k)
    observed = prob(k1)
    lo, hi = max(0, total_k - n2), min(n1, total_k)
    return min(1.0, sum(prob(a) for a in range(lo, hi + 1) if prob(a) <= observed * (1 + 1e-9)))

print(wilson(21, 30), fisher_two_sided(21, 30, 0, 30))
```
