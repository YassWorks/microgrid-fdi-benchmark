# Microgrid FDI Benchmark: MPC vs RL under learned sensor attacks

A matched benchmark for one question: when a learned attacker falsifies the sensor readings of a microgrid energy management system (EMS), how do an optimization-based controller and a reinforcement learning controller compare, plain and hardened?

- One simulated microgrid, one cost function, one observation and one attack budget for every controller.
- Four controllers: MPC (24-hour linear program), robust MPC (worst-case constraints), SAC, adversarially trained SAC.
- Attackers: random noise, constant bias, and a SAC attacker trained against each controller.
- Metrics: operating cost, energy not served, loss-of-load hours.

Authors: Mohamed Yassine Kallel and Aymen Abid (INSAT, University of Carthage).

## Results

RESULTS_PLACEHOLDER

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

## Reproduce the paper

[docs/reproduce.md](docs/reproduce.md) lists every command: training the controllers and attackers, the evaluation run, and building the tables, figures and PDF. The trained models used in the paper are in [models/](models/) and the per-episode results are in [results/main/](results/main/), so the evaluation and the figures can be rebuilt without training.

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
app/scripts/             train, evaluate, make_figures
app/tests/               Test suite
models/                  Trained controllers and attackers
results/                 Saved benchmark results
paper/                   LaTeX source of the paper
docs/                    Documentation
```

## Citing

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
