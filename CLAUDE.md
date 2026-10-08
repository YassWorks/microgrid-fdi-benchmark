# PPP: adversarial resilience of microgrid EMS (RL vs OR)

Research code for one question: when an RL attacker spoofs sensor readings (false data injection), does an RL energy manager (SAC) hold up better than an OR one (myopic Gurobi LP)? Authors: Mohamed Yassine Kallel and Aymen Abid (INSAT, Spring 2026). The simulator and the idea are final. The current work is the paper, so correct numbers matter more than new features.

## Where to look

| Task | Read |
|---|---|
| Physics, components, step order | `docs/environment/README.md`, `app/src/env/composite/microgrid_system.py` |
| Reward and penalties | `docs/reward/README.md`, `app/src/env/evaluation/reward.py` |
| SAC, wrappers, attacker, alternating training | `docs/RL/README.md`, `app/src/rl/`, `app/src/attacks/` |
| OR baseline | `app/src/solver/myopic_lp.py`, `app/src/env/components/ems/deterministic_ems.py` |
| Evaluation numbers (RL/OR x clean/attacked) | `app/src/evaluation/robustness.py`, `app/scripts/evaluate_attack_robustness.py` |
| Which EMS, attacker and model files are live | `app/src/config/components.yml` (single source of truth) |
| Report draft | `report/` on the `report` branch: `git show report:report/<file>` |

Skip unless asked: `app/src/env/rendering/` (pygame UI), `compose.yml`, `Dockerfile`.

## Commands

- Tests: `uv run pytest -q`. Run the whole suite, it is fast.
- Lint: `uv run ruff check app`. Do not `ruff format` a whole file you only touch lightly: many files are not formatted yet, and the diff would hide your change.
- Evaluation, headless: `uv run python -m app.scripts.evaluate_attack_robustness --episodes <n>`. Writes JSON and CSV to `reports/attack_robustness/`. Use the `eval-run` skill for any number that may reach the paper.
- Live window: `uv run python -m app.main`. It takes no flags and uses the EMS in `components.yml`.
- Train clean SAC: `python -m app.src.rl.models.sac_agent`. Alternating attacker/victim training: `python -m app.src.attacks.train.alternating_loop`. Both request `device="cuda"` and silently fall back to CPU. `uv sync` installs the CPU torch build from `uv.lock`, so train from an env with a CUDA build. Timesteps and smoothing alpha come from `.env` (`DEFAULT_TOTAL_TIMESTEPS`, `DEFAULT_SMOOTHING_ALPHA`).

## Simulator facts that are easy to get wrong

- One bus: `P_gen + P_battery + P_grid = P_load`. Battery > 0 discharges, < 0 charges. Grid > 0 imports (buys), < 0 exports (sells).
- Step length (`dt_hours`) and episode length (`episode_horizon`) are set in `app/src/env/microgrid.py`. Energy per step is power times `dt_hours`.
- The EMS does not get the last word on the grid. `MicrogridSystem.step` moves the grid flow off the EMS setpoint to close any imbalance, and the rest becomes curtailment (surplus) or blackout (deficit). `info["grid_power"]` is the actual flow, not the request.
- Blackout, or a negative balance, ends the episode with a large penalty (`penalties` in `components.yml`).
- `obs["balance"]` is `balance / initial_balance`, not money. Money is `info["balance"]`.
- `ctx["time"]` is the absolute step count, not the hour of day.
- Every flattener walks dict keys in sorted order: `MicrogridObsWrapper`, `MicrogridActionWrapper`, `RLAttacker`, `AdversarialAttackWrapper`. They must stay in sync.
- The attacker only changes observations, at env scope, after the system builds them. It shifts the leaf keys in `_SPOOFABLE_LEAF_KEYS` (`app/src/attacks/rl_attacker.py`) by at most `max_delta` in raw units. The attacker was trained against the RL victim only, so against the OR baseline it is a transfer attack.

## Models and config are coupled

A saved model (`models/*.zip` + its `*_vecnormalize.pkl`) fits exactly one observation and action layout. Adding, removing or renaming a component in `components.yml`, or changing an `observation_spec`, `obs_history` or the attacker's `k_history`, breaks every saved model. A change in dimension raises on load. A change that keeps the dimension (a rename that sorts differently, two same-type components swapped) loads fine and runs wrong. After such a change, retrain and point `components.yml` at the new files. Commit a model only when `components.yml` points at it.

## Known issues (update this list when one is fixed)

These change the paper's results. Read them before writing or checking any claim.

- The attack budget is in raw units. `max_delta` bounds the absolute shift of every spoofed key, so it is a large relative change on small-scale signals (price, SOC, cloud cover) and a negligible one on large-scale signals (power, available power, temperature). "The attack has no effect on RL" may describe the budget more than the defender.
- Smoothing alpha may differ between training and inference. Training reads `DEFAULT_SMOOTHING_ALPHA` from `.env`. `SacPolicyAdapter.bind_env` (`app/src/rl/inference.py`) always uses the wrapper's default alpha. A model trained with another alpha is evaluated with the wrong smoothing.
- Attacked runs do not repeat exactly. `RLAttacker` samples its action (`deterministic=False`) and nothing seeds torch, so the same seed gives slightly different attacked results on each run. Clean runs repeat.

## Research integrity

- Every number in the paper or report must trace back to a command, seeds, model files, config and git commit. Run evaluations through the `eval-run` skill so that record exists.
- Never write a number from memory or copy it from an old draft. Re-run, or quote the saved result file.
- Results from before these fixes are stale, including the old report draft: the LP solver read the normalized balance as money, the daily price and load profiles used absolute time as the hour, and curtailment could exceed generation. Re-run them.
- A causal claim ("OR fails because...") needs a measurement, not a plausible story. Check it against the known issues first.
- Before a section is final, run the `claim-audit` skill on it.

## Conventions

- Conventional Commits: `<type>: <description>`, no space before the colon (`feat: ...`, not `feat : ...`).
- CI (`.github/workflows/ci.yml`) runs `uv sync --locked`, `ruff check app` and the tests on every PR and on push to `main`. It does not block merging, so check it is green before you merge.
- `.python-version` pins Python. Without it uv picks the newest Python, which may have no pygame wheel, and the install fails.
- Keep PRs small and single-purpose. When behavior changes, update the matching `docs/` page in the same change.
- New component: subclass the base in `app/src/env/components/<kind>/`, declare `observation_spec`, and register it in both `COMPONENT_REGISTRY` and `COMPONENT_TYPE_MAP` (`app/src/config/component_registry.py`). Template in `docs/environment/README.md`.

## Project skills (`.claude/skills/`)

- `eval-run`: run the RL/OR x clean/attacked evaluation and record its provenance.
- `claim-audit`: check a paper or report section against the code and the results.
- `red-team-review`: adversarial review of a diff, with tripwires for this repo.
