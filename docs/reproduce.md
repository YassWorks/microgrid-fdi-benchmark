# Reproduce the paper

Every number, table and figure in the paper comes from two result folders: `results/main` for the paper's tables and `results/backup` for the plant with battery discharge. This page lists the commands that produce the models, those results, and the tables and figures. Run everything from the repo root.

The trained models and the results are release assets, so you can start at step 3 (evaluation) or step 4 (tables and figures).

## 0. Setup

```bash
uv sync
uv run pytest -q
```

## Trained models and saved results

Models and results are not tracked by git. Both are attached to release [v2.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v2.0.0). Download them and unpack them at the repo root:

```bash
gh release download v2.0.0 --repo YassWorks/microgrid-fdi-benchmark --pattern models.zip --pattern results.zip
uv run python -m zipfile -e models.zip .
uv run python -m zipfile -e results.zip .
```

- `models.zip` fills `models/` with the 10 SAC controllers and 37 attackers behind the paper.
- `results.zip` fills `results/main/` and `results/backup/`, each with `episodes.csv` and `provenance.json`. `results/main/` also holds `learning_curves.csv` and `shedding_hours.csv`. The steps below write to the same folders, so use another `--out` to keep the released files for comparison.
- Each model is two files: `<name>.zip` (the SAC networks) and `<name>_vecnormalize.pkl` (the observation statistics).
- `provenance.json` lists the SHA-256 hash of every model file under `models_sha256`.
- Skip `models.zip` if you train the models yourself (step 1). Retraining is seeded but is not guaranteed to give identical files on another machine, so use the released files to reproduce the saved results.
- The five starting checkpoints `rl_pre_s*` are not in the archive. They are only needed to train the SAC controllers, and training creates them.

## 1. Training

```bash
uv run python -m app.scripts.train_all --workers 8
```

This runs the 77 jobs behind the paper: 10 SAC controllers (five seeds, plain and hardened), their five shared starting points, five pool attackers and two attackers against each of the 16 controllers (the ten SAC policies, five planners and the rule). `--dry-run` lists them. An interrupted run continues where it stopped, and `--only <regex>` trains a part.

- Every process uses one CPU thread. The full list is 10.9 million steps, about 15 hours on 4 cloud cores.
- Both SAC controllers of a seed have seen 600000 steps, so the hardened one is not simply the better-trained one.
- Attackers train at a 20% budget and are evaluated at every budget. The saved attacker is the one that did the most damage on the validation weeks (seeds 2000 to 2019).
- Continuing a controller needs its replay buffer (`<path>_replay.pkl`), which is not published.

## 2. Learning curves

Only run this after step 1. It reads the logs of your own training, so with downloaded models it would replace the released `learning_curves.csv` with an empty one.

```bash
mkdir -p results/main
uv run python -m app.scripts.train_all --curves results/main/learning_curves.csv
```

## 3. Evaluation

Every controller faces every scripted attack and every learned attacker at every budget:

```bash
SAC="$(echo models/rl_s{0..4} models/rl_adv_s{0..4})"
ATTACKERS="$(ls models/atk_*.zip | sed 's/\.zip$//')"
uv run python -m app.scripts.evaluate --out results/main --episodes 30 --workers 8 \
    --controllers rule mpc mpc_headroom_20 mpc_headroom_30 mpc_robust mpc_robust_05 mpc_robust_20 mpc_misforecast $SAC \
    --attacks noise bias_optimistic bias_pessimistic $ATTACKERS \
    --epsilons 0.05 0.1 0.2
```

The extra check with a plant that also discharges its batteries before shedding load goes to its own folder. It uses 31 of the 37 attackers, without the six trained against the rule and the two protections built for 20%:

```bash
BACKUP_ATTACKERS="$(echo "$ATTACKERS" | grep -v -e atk_rule_ -e atk_mpc_headroom_30_ -e atk_mpc_robust_20_)"
uv run python -m app.scripts.evaluate --out results/backup --backup-discharge --episodes 30 --workers 8 \
    --controllers rule mpc mpc_headroom_20 mpc_robust $SAC \
    --attacks noise bias_optimistic bias_pessimistic $BACKUP_ATTACKERS \
    --epsilons 0.1 0.2
```

- Each scenario runs 30 episodes of 720 hours on test seeds 1000 to 1029.
- The output folder holds `episodes.csv` and `provenance.json` (command, commit, uncommitted code changes, config, model hashes, package versions).
- `--append` keeps the scenarios already saved and runs only the missing ones. The released results were built this way in several parts, listed under `earlier_runs`.
- In the released files, `git_commit` names the commit of this repository that holds the evaluation code. Most parts ran before the planner could solve an hour again after a solver stall. That step only acts in hours that stopped a run with an error, so it does not change a saved row.
- A scenario is deterministic given its seed on one machine. On another machine the solver can pick a different one of several equally cheap plans, so attacked MPC runs can differ in single episodes.
- The first run takes about 30 CPU core hours. Set `OMP_NUM_THREADS=1` so that the workers do not compete for threads.

This writes the file behind the statements on how often a controller imports at the limit and what the batteries do in the hours with shed load:

```bash
uv run python -m app.scripts.shedding_hours --out results/main/shedding_hours.csv \
    --pairs mpc:none mpc_headroom_20:none models/rl_s0:none mpc:models/atk_mpc_robust_r0 \
    rule:bias_pessimistic rule:none models/rl_s1:models/atk_rl_s1_r0 mpc_robust:none
```

## 4. Tables and figures

```bash
uv run python -m app.scripts.make_figures --results results/main
uv run python -m app.scripts.make_figures --results results/backup
uv run python -m app.scripts.live_screenshot --out results/main/figures/live_view.png --controller mpc \
    --attack models/atk_mpc_robust_r0 --epsilon 0.1 --hour 115 --theme light --size 1390 2200 --scale 2
uv run python -m app.scripts.live_screenshot --out docs/images/live_view.gif --controller mpc \
    --attack models/atk_mpc_robust_r0 --epsilon 0.1 --hour 115 --theme light --size 1400 860 --scale 1.1
```

`make_figures` writes the paper's tables (LaTeX) and figures (PDF and PNG) to `figures/` inside the results folder. Use `--out` for another folder. The budget figure in the README is a copy of `results/main/figures/fig_budget.png`. The same folder gets the files behind the numbers in the text:

- `scenario_means.csv`: mean over episodes for every controller, attack and budget.
- `family_summary.csv`: mean, spread over the SAC policies and 95% interval of every controller family, clean and under its costliest attack of each kind.
- `paired_gaps.csv`: differences in total cost between two families over the same test months, with 95% intervals.
- `sac_seeds.csv`: every SAC policy on its own.
- `lost_load_price.csv`: total cost at the reference budget for other prices of lost load.

Two figures are not in the paper: `fig_transfer` (shed load for every attack source and controller family) and `fig_curves` (learning curves on the validation weeks).

`live_screenshot` saves the frame of the live renderer shown in the paper: the plain MPC under a learned attack at a 10% budget, in the 115th hour of the episode with seed 1000, in which it sheds 7.2 kWh. It needs no display. The paper shows the upper part of the image. The second command writes the GIF in the README, which plays the 12 hours that lead to the same moment.
