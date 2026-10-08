# PPP: adversarial resilience of microgrid EMS (RL vs OR)

Research code for one question: when an RL attacker spoofs sensor readings (false data injection), does an RL energy manager (SAC) hold up better than an OR one (myopic Gurobi LP)? The simulator is final. The current work is the paper, so correct numbers matter more than new features.

## Commands

- Tests: `uv run pytest -q`. Run the whole suite.
- Lint: `uv run ruff check app`. Do not `ruff format` a whole file you only touch lightly: many files are not formatted yet, and the diff would hide your change.
- Evaluation: use the `eval-run` skill.
- Training needs a CUDA torch build. `uv sync` installs the CPU build, and training silently falls back to CPU.

## Rules

- `app/src/config/components.yml` is the single source of truth for the live EMS, attacker and model files.
- A saved model fits exactly one observation and action layout. Changing a component, an `observation_spec` or a history length breaks the saved models: retrain and point `components.yml` at the new files.
- Every number in the paper or report comes from a saved `eval-run` result, never from memory or an old draft. Run `claim-audit` on a section before it is final.
- Conventional Commits, no space before the colon (`feat: ...`). Keep PRs small. When behavior changes, update the matching `docs/` page in the same change.
- CI runs lint and tests on every PR and on push to `main`.
