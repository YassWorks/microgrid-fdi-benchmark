# Microgrid FDI benchmark: RL vs MPC

Research code for one question: when a learned attacker falsifies the sensor readings of a microgrid energy management system, how do an optimization-based controller (rolling-horizon MPC) and an RL controller (SAC) compare, plain and hardened?

## Commands

- Tests: `uv run pytest -q`. Run the whole suite.
- Lint and format: `uv run ruff check app` and `uv run ruff format app`.
- Training: `uv run python -m app.scripts.train --help`. CPU only; one thread per process, so run several in parallel.
- Evaluation: use the `eval-run` skill.
- Tables and figures: `uv run python -m app.scripts.make_figures`.

## Rules

- `config.yml` is the single source of truth for the microgrid, its costs and the named controllers.
- A saved model fits exactly one observation and action layout. Changing a component or an `observation_spec` breaks the saved models: retrain.
- The MPC mirrors the plant's balance, limits and costs by hand. A change to `MicrogridSystem.step`, the battery or a component model needs the matching change in `app/src/ems/mpc.py` or the component's `forecast`.
- Every published number comes from a saved `results/<run>/episodes.csv` with its `provenance.json`, never from memory.
- `models/` and `results/` are not in git. The models and results behind the paper are release assets.
- Conventional Commits, no space before the colon (`feat: ...`). Keep PRs small. When behavior changes, update the matching `docs/` page in the same change.
- CI runs lint, a format check and tests on every PR and on push to `main`.
