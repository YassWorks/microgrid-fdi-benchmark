---
name: eval-run
description: Run the controller-vs-attack benchmark (MPC and RL controllers, clean and under scripted or learned sensor attacks) and save per-episode results with a provenance record, so every resulting number can be cited and reproduced. Use whenever the user wants results, numbers, a comparison table, unserved energy, costs, plot data, "re-run the evaluation", "get fresh numbers for the paper", "how does RL compare to MPC now", or after any change to the env, costs, MPC, attackers or models when numbers need refreshing. Prefer this over calling the evaluation script ad hoc.
argument-hint: "[controllers, attacks, epsilons or episodes]"
---

# eval-run

Produce benchmark results in a form the paper can cite. `app/scripts/evaluate.py` runs every controller under every attack on the same seeds and writes one row per episode plus a provenance file. This skill adds a pre-flight check and a reporting format.

## 1. Pre-flight

Check, then say in one line each what you found:

- Models: every controller and attacker path passed on the command line has both `<path>.zip` and `<path>_vecnormalize.pkl`.
- Git state: `git status --short`. Uncommitted changes in `app/` or `config.yml` mean the results describe code that is in no commit. That is allowed for exploration, never for a paper number. Say which it is.

## 2. Run

From the repo root:

```
uv run python -m app.scripts.evaluate --out results/<run> \
    --controllers mpc mpc_robust models/rl_s0 models/rl_adv_s0 \
    --attacks noise bias_optimistic bias_pessimistic models/atk_mpc_s0 \
    --epsilons 0.05 0.1 0.2 --episodes 30 --workers 8
```

- Controllers: names under `controllers` in `config.yml`, or saved SAC controller paths without extension.
- Attacks: `noise`, `bias_optimistic`, `bias_pessimistic`, or saved SAC attacker paths. The clean scenario always runs.
- Seeds: paper numbers use the default test seeds (1000 to 1029). Training never sees a fixed seed list, so these are held out. For a quick direction check use `--episodes 3` and label the result "smoke run".
- Every scenario is deterministic given its seed, including attacked ones. The same seed gives every controller the same weather, load and price, so compare per seed (paired).
- `--append` keeps the scenarios already saved in `--out` and runs only the missing ones, for example after training one more attacker. It refuses when `app/src`, `app/scripts/evaluate.py`, `config.yml` or the dependencies differ from the commit of the saved run, or when the seeds differ. `provenance.json` then lists the earlier runs under `earlier_runs`.
- Rough speed on a laptop core: MPC about 500 to 900 hours per second, RL about 2500. One scenario is `episodes * 720` hours.

Outputs in `results/<run>/`: `episodes.csv` (one row per controller, attack, epsilon and seed) and `provenance.json` (command, git commit and uncommitted code changes, full config, sha256 of every model file, package versions).

## 3. Report

Keep it short:

- First line: run name, episode count, smoke run or paper run, commit.
- One table, one row per controller and attack: mean operating cost in $ per day, mean unserved energy in kWh per episode, mean loss-of-load hours, n.
- Path of the results folder.

## Rules

- Never edit a results file by hand, and never mix rows from runs with different provenance in one table.
- Report n next to every mean.
- `operating_cost` excludes the value-of-lost-load charge; `total_cost` includes it. Say which one a number is.
- A learned attacker was trained against one controller. Against any other controller it is a transfer attack: label it that way.
- Results are evidence, not conclusions. Do not explain a difference here. That needs a measurement that isolates the cause.
- Never commit anything under `results/`. The run behind the paper is published as `results.zip` on the release.
