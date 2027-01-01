# Contributing

Issues and pull requests are welcome.

## Setup

```bash
uv sync
uv run pytest -q
```

## Before opening a pull request

- `uv run ruff check app` and `uv run ruff format app` pass.
- `uv run pytest -q` passes. Add a test for every behavior change.
- Commit messages follow Conventional Commits (`feat: ...`, `fix: ...`, `docs: ...`).
- Keep pull requests small. When behavior changes, update the matching page in `docs/` in the same pull request.

## Changes that affect results

A change to the simulator, the costs, a controller, an attacker or `config.yml` can change every number in the released results and in the paper.

- Say so in the pull request description.
- The MPC mirrors the simulator's power balance, limits and costs by hand (`app/src/ems/mpc.py`). Change both sides together.
- Saved models fit one observation and action layout. If the layout changes, the models in `models/` must be retrained.

## Good first contributions

- A new attacker (subclass `BaseAttacker`, see `docs/attacks.md`).
- A new controller (subclass `BaseEMS`, see `docs/controllers.md`).
- A new component, for example a diesel generator or a controllable load (see `docs/simulator.md`).
