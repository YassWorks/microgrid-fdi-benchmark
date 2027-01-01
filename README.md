# Microgrid FDI Benchmark: MPC vs RL under learned sensor attacks

[![CI](https://github.com/YassWorks/microgrid-fdi-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/YassWorks/microgrid-fdi-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v2.0.0-blue.svg)](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v2.0.0)

A shared benchmark for one question: when a learned attacker falsifies the sensor readings of a microgrid energy management system (EMS), how do an optimization-based controller and a reinforcement learning controller compare, plain and hardened?

- One simulated microgrid, one cost function, one observation and one attack budget for every controller.
- Five controllers: MPC (24-hour linear program), MPC with a fixed safety margin, robust MPC (worst-case constraints), SAC, adversarially trained SAC. A simple rule serves as a reference.
- Attackers: random noise, constant bias, and SAC attackers trained with the same effort against each controller.
- Metrics: total cost, energy not served, loss-of-load hours.

Authors: Mohamed Yassine Kallel and Aymen Abid (INSAT, University of Carthage).

## Results

Total cost in $ per day, and in brackets the energy not served in kWh per month, without attack and under the strongest attack found for each controller. Means over 30 test months of 30 days; SAC rows are also means over five training seeds. A negative cost is a profit.

| Controller | No attack | 5% attack | 10% attack | 20% attack |
|---|---|---|---|---|
| Rule | 21.9 (20.8) | 27.1 (19.1) | 32.0 (17.8) | 44.0 (85.2) |
| MPC | -31.9 (0.0) | -18.1 (10.8) | 3.5 (31.0) | 68.6 (67.1) |
| MPC with a 20 kW margin | -31.8 (0.0) | -20.7 (0.0) | -4.5 (0.0) | 52.8 (35.7) |
| Robust MPC, built for 10% | -29.0 (0.0) | -18.1 (0.0) | -2.3 (0.0) | 64.1 (70.0) |
| SAC | -17.8 (1.6) | -10.6 (2.8) | 5.7 (6.1) | 86.5 (38.3) |
| Adversarially trained SAC | -16.8 (2.0) | -12.4 (2.8) | 3.3 (4.6) | 69.6 (20.5) |
| Built for 20%: MPC with a 30 kW margin | -31.1 (0.4) | -20.7 (0.3) | -4.6 (0.0) | 44.8 (0.0) |
| Built for 20%: robust MPC | -24.1 (2.0) | -14.1 (2.0) | -0.2 (0.0) | 39.0 (0.0) |

![Energy not served and total cost against the attack budget](docs/images/fig_budget.png)

- The plant has a charge interlock: before load is shed, the batteries stop charging. With it, a 10% attack costs mostly money.
- A 20 kW margin costs nothing measurable without attack and beats the plain MPC, the robust MPC and both SAC versions under the strongest attack found at every budget.
- At a 20% budget none of them does well. Even the rule, which ignores prices, is cheaper there than the 20 kW margin, although it sheds the most. A robust MPC built for 20% is the best at that budget but costs $7.7 more per day without attack. A 30 kW margin gets more than half of that gain for $0.6 per day.
- The attacker decides the ranking. With noise and bias alone, adversarially trained SAC would look best at a 20% budget. Attackers trained against it put it behind the margin.
- Adversarial training helps against the attacks it was trained with. Against attackers trained afterwards we measured no clear benefit.

Every number comes from the per-episode results in `results.zip`, attached to release [v2.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v2.0.0): `main`, and `backup` for a plant that may discharge its batteries before it sheds load. `make_figures` builds the tables, figures and summary files from them.

Limits to keep in mind: one simulated single-bus microgrid, SAC trained for 600,000 steps on five seeds with untuned settings, and attackers that are not required to hide from a detector. A learned attacker shows damage that is possible, not the worst case.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. Everything runs on CPU. The LP solver (HiGHS) is open source and installs with the other dependencies.

```bash
uv sync

# Tests (about a minute)
uv run pytest -q

# Evaluate both planners, clean and under scripted attacks (about 2 minutes)
uv run python -m app.scripts.evaluate --out results/quick \
    --controllers mpc mpc_robust --attacks noise bias_optimistic --episodes 5

# Watch a controller in the live Pygame renderer (set `live` in config.yml)
uv run python -m app.main
```

The live view shows the bus as a bar with everything that feeds it above everything that draws from it, next to the real sensor readings and the ones the controller received ([controls](docs/simulator.md#live-view)). Here a learned attack on the plain MPC ends in shed load:

![Live view of the simulated microgrid](docs/images/live_view.gif)

## Reproduce the paper

This repository is the code behind the paper. [docs/reproduce.md](docs/reproduce.md) lists every command: training the controllers and attackers, the evaluation run, and building the tables and figures. The trained models and the per-episode results are not in git: they are the `models.zip` and `results.zip` assets of release [v2.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v2.0.0), unpacked into `models/` and `results/`. With both, the evaluation and the figures can be rebuilt without training.

```bash
gh release download v2.0.0 --repo YassWorks/microgrid-fdi-benchmark --pattern models.zip --pattern results.zip
uv run python -m zipfile -e models.zip .
uv run python -m zipfile -e results.zip .
```

## How it works

| Topic | Page |
|---|---|
| Microgrid model, cost, observation, seeds | [docs/simulator.md](docs/simulator.md) |
| MPC, robust MPC, SAC, adversarial training | [docs/controllers.md](docs/controllers.md) |
| Threat model, scripted and learned attackers | [docs/attacks.md](docs/attacks.md) |
| Commands behind every number in the paper | [docs/reproduce.md](docs/reproduce.md) |

The attack in one line: every sensor reading `r` reaches the EMS as `r * (1 + epsilon * a)` with `a` in [-1, 1]. `epsilon` is the budget (0.1 means up to 10% error on each reading).

## Repository layout

```
config.yml               Microgrid, costs and named controllers (single source of truth)
app/src/env/             Gymnasium environment, components, renderer
app/src/ems/             Controllers: MPC (HiGHS), RL and a rule
app/src/attacks/         Attack model and attackers
app/src/rl/              SAC training for controllers and attackers
app/src/evaluation/      Benchmark runner, per-episode results, provenance
app/scripts/             train, train_all, evaluate, make_figures, shedding_hours, attack_profile, live_screenshot
app/tests/               Test suite
models/                  Trained controllers and attackers (not in git, see the v2.0.0 release)
results/                 Saved benchmark results (not in git, see the v2.0.0 release)
docs/                    Documentation
```

## Citing

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
