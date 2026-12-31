# Microgrid FDI Benchmark: MPC vs RL under learned sensor attacks

[![CI](https://github.com/YassWorks/microgrid-fdi-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/YassWorks/microgrid-fdi-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v1.0.0)

A matched benchmark for one question: when a learned attacker falsifies the sensor readings of a microgrid energy management system (EMS), how do an optimization-based controller and a reinforcement learning controller compare, plain and hardened?

- One simulated microgrid, one cost function, one observation and one attack budget for every controller.
- Four controllers: MPC (24-hour linear program), robust MPC (worst-case constraints), SAC, adversarially trained SAC.
- Attackers: random noise, constant bias, and a SAC attacker trained against each controller.
- Metrics: operating cost, energy not served, loss-of-load hours.

Authors: Mohamed Yassine Kallel and Aymen Abid (INSAT, University of Carthage).

## Results

Means over 30 test episodes of 30 days. SAC rows are the mean over three training seeds. "Strongest" is the costliest of all scripted and learned attacks evaluated on that controller. A negative cost is a profit.

| Controller | Operating cost, no attack ($/day) | Shed load, no attack (kWh) | Shed load, strongest 5% attack (kWh) | Shed load, strongest 10% attack (kWh) | Shed load, strongest 20% attack (kWh) |
|---|---|---|---|---|---|
| MPC | -31.9 | 0.0 | 564 | 1242 | 3127 |
| Robust MPC (built for 10%) | -29.0 | 0.0 | 0.4 | 2.8 | 1672 |
| SAC | -5.5 | 6.2 | 11 | 74 | 739 |
| Adversarially trained SAC | -6.9 | 5.0 | 8 | 39 | 467 |

![Energy not served and operating cost against the attack budget](paper/generated/fig_budget.png)

- Plain MPC is the cheapest controller and the most fragile. Under noise, optimistic bias and its strongest learned attacker at a 10% budget, 97 to 98% of the energy it sheds is shed in hours in which it charges its batteries.
- A worst-case constraint (robust MPC) removes this failure for $2.9 per day, up to the attack budget it is built for and not beyond. Inside that budget only the pessimistic bias leaves any shed load (2.8 kWh, most of it in one episode).
- SAC is costlier and far less fragile, but attackers trained against a SAC policy at a 20% budget break it, mostly in the same way (70 to 95% of the shed energy while charging).
- Adversarial training lowers the cost of SAC under the scripted attacks it was trained with. Against attackers trained afterwards its protection is inconsistent: much better for one training seed, equal or worse for the other two.
- Scripted attacks alone understate the shed load of SAC. At a 20% budget the learned attackers shed 2 to 15 times more, depending on the policy.

The paper is in [paper/main.pdf](paper/main.pdf). Every number comes from [results/main/episodes.csv](results/main/episodes.csv); [paper/generated/](paper/generated/) holds the tables, figures and summary files built from it.

Limits to keep in mind: one simulated single-bus microgrid, SAC trained for 250,000 steps on three seeds, and attackers that are not required to hide from a detector. A learned attacker shows damage that is possible, not the worst case.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. Everything runs on CPU. The LP solver (HiGHS) is open source and installs with the other dependencies.

```bash
uv sync

# Tests (about 10 s)
uv run pytest -q

# Evaluate both planners, clean and under scripted attacks (about 2 minutes)
uv run python -m app.scripts.evaluate --out results/quick \
    --controllers mpc mpc_robust --attacks noise bias_optimistic --episodes 5

# Watch a controller in the live Pygame renderer (set `live` in config.yml)
uv run python -m app.main
```

The live view shows the bus as a bar with everything that feeds it above everything that draws from it, next to the real sensor readings and the ones the controller received ([controls](docs/simulator.md#live-view)):

![Live view of the simulated microgrid](paper/figures/live_view.png)

## Reproduce the paper

[docs/reproduce.md](docs/reproduce.md) lists every command: training the controllers and attackers, the evaluation run, and building the tables, figures and PDF. The per-episode results are in [results/main/](results/main/). The trained models used in the paper are not in git: they are the `models.zip` asset of release [v1.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v1.0.0), unpacked into `models/`. With both, the evaluation and the figures can be rebuilt without training.

```bash
gh release download v1.0.0 --repo YassWorks/microgrid-fdi-benchmark --pattern models.zip
uv run python -m zipfile -e models.zip .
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
app/src/ems/             Controllers: MPC (HiGHS) and RL
app/src/attacks/         Attack model and attackers
app/src/rl/              SAC training for controllers and attackers
app/src/evaluation/      Benchmark runner, per-episode results, provenance
app/scripts/             train, evaluate, make_figures, shedding_hours, attack_profile, live_screenshot
app/tests/               Test suite
models/                  Trained controllers and attackers (not in git, see the v1.0.0 release)
results/                 Saved benchmark results
paper/                   LaTeX source of the paper
docs/                    Documentation
```

## Citing

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
