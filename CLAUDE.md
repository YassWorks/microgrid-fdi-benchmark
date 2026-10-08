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
| Report draft (11 chapters + plots) | `report/` on the `report` branch: `git show report:report/<file>` |

Skip unless asked: `app/src/env/rendering/` (pygame UI), `compose.yml`, `Dockerfile`.

## Commands

- Tests: `uv run pytest -q` (70 tests, about 5 s). Run the whole suite, it is cheap.
- Lint: `uv run ruff check app`. Do not `ruff format` a whole file you only touch lightly: 23 files are not formatted yet, and the diff would hide your change.
- Evaluation, headless: `uv run python -m app.scripts.evaluate_attack_robustness --episodes 30`. Writes JSON and CSV to `reports/attack_robustness/`. Use the `eval-run` skill for any number that may reach the paper.
- Live window: `uv run python -m app.main`. It takes no flags (the README's `--render` and `--episodes` are stale). It uses the EMS in `components.yml` and runs 100 episodes.
- Train clean SAC: `python -m app.src.rl.models.sac_agent`. Alternating attacker/victim training: `python -m app.src.attacks.train.alternating_loop`. Both request `device="cuda"` and silently fall back to CPU. `uv sync` installs the CPU torch build from `uv.lock`, so train from an env with a CUDA build. Timesteps and smoothing alpha come from `.env` (`DEFAULT_TOTAL_TIMESTEPS`, `DEFAULT_SMOOTHING_ALPHA`).

## Simulator facts that are easy to get wrong

- One bus: `P_gen + P_battery + P_grid = P_load`. Battery > 0 discharges, < 0 charges. Grid > 0 imports (buys), < 0 exports (sells).
- One step is one hour (`dt_hours = 1`), so kW and kWh per step are the same number. An episode is 720 steps (30 days).
- The EMS does not get the last word on the grid. `MicrogridSystem.step` moves the grid flow off the EMS setpoint to close any imbalance, and the rest becomes curtailment (surplus) or blackout (deficit). `info["grid_power"]` is the actual flow, not the request.
- Blackout, or a balance below 0, ends the episode with a large penalty (`penalties` in `components.yml`).
- `obs["balance"]` is `balance / initial_balance`, not money. Money is `info["balance"]`.
- `ctx["time"]` is the absolute step count, not the hour of day. Only `time % 24` repeats daily.
- Every flattener walks dict keys in sorted order: `MicrogridObsWrapper`, `MicrogridActionWrapper`, `RLAttacker`, `AdversarialAttackWrapper`. They must stay in sync.
- The attacker only changes observations, at env scope, after the system builds them. It shifts the leaf keys in `_SPOOFABLE_LEAF_KEYS` (`app/src/attacks/rl_attacker.py:16`) by at most `max_delta` in raw units. The attacker was trained against the RL victim only, so against the OR baseline it is a transfer attack.

## Models and config are coupled

A saved model (`models/*.zip` + its `*_vecnormalize.pkl`) fits exactly one observation and action layout. Adding, removing or renaming a component in `components.yml`, or changing an `observation_spec`, `obs_history` or the attacker's `k_history`, breaks every saved model. A change in dimension raises on load. A change that keeps the dimension (a rename that sorts differently, two same-type components swapped) loads fine and runs wrong. After such a change, retrain and point `components.yml` at the new files. Commit a model only when `components.yml` points at it.

## Known issues (verified 2026-10-08, update this list when one is fixed)

These change the paper's results. Read them before writing or checking any claim.

1. The OR baseline has a unit bug. `myopic_lp.py:53,128,209` treats the normalized `obs["balance"]` (about 1.0) as money in its bankruptcy constraint, so it thinks it can afford only about 1/price, roughly 5 kW of import. On a clean env with no attacker, it falls back to the "all batteries at max discharge" heuristic on about 25% of steps, reporting "bankruptcy risk" while holding 1000 to 1900 money, and blacks out within 21 to 202 steps (seeds 0 to 2). A fix with a test sits unmerged on `origin/fix/lp-solver-normalized-balance`. RL-vs-OR results from before that fix (including "OR survives 0/30") say nothing about OR itself.
2. Daily peaks exist only on day 1. `pricing.py:16` and `load.py:15-17` use `ctx["time"]` as if it were the hour. The evening price doubling and the load peaks happen once per episode. From day 2 on, price is flat at about 0.2 and load at about 20 kW per unit. Claims about evening peaks or delayed (temporal) attacks only hold for day 1.
3. The attack budget is in raw units. With `max_delta = 0.05`, the trained attacker moves price by 13 to 15%, SOC and cloud cover by about 9%, and power, available power and temperature by about 0.2% (seed 0, 200 steps). "The attack has no effect on RL" may describe the budget more than the defender.
4. Smoothing alpha may differ between training and inference. Training reads `DEFAULT_SMOOTHING_ALPHA` from `.env`. `SacPolicyAdapter.bind_env` (`app/src/rl/inference.py:71`) always uses the wrapper default of 0.7. A model trained with another alpha is evaluated with the wrong smoothing.
5. Attacked runs do not repeat exactly. `RLAttacker` samples its action (`deterministic=False`, `rl_attacker.py:210`) and nothing seeds torch, so the same seed gives slightly different attacked results on each run. Clean runs repeat.

## Research integrity

- Every number in the paper or report must trace back to a command, seeds, model files, config and git commit. Run evaluations through the `eval-run` skill so that record exists.
- Never write a number from memory or copy it from an old draft. Re-run, or quote the saved result file.
- A causal claim ("OR fails because...") needs a measurement, not a plausible story. Check it against the known issues first.
- Before a section is final, run the `claim-audit` skill on it.

## Conventions

- Conventional Commits: `<type>: <description>`, no space before the colon (`feat: ...`, not `feat : ...`).
- CI runs the tests only after a PR is merged into `main` (`.github/workflows/ci.yml`), so it never blocks a PR. Run `uv run pytest -q` before you push.
- Keep PRs small and single-purpose. When behavior changes, update the matching `docs/` page in the same change.
- New component: subclass the base in `app/src/env/components/<kind>/`, declare `observation_spec`, and register it in both `COMPONENT_REGISTRY` and `COMPONENT_TYPE_MAP` (`app/src/config/component_registry.py`). Template in `docs/environment/README.md` section 8.

## Project skills (`.claude/skills/`)

- `eval-run`: run the RL/OR x clean/attacked evaluation and record its provenance.
- `claim-audit`: check a paper or report section against the code and the results.
- `red-team-review`: adversarial review of a diff, with tripwires for this repo.
