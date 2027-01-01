# Reproduce the paper

Every number, table and figure in the paper comes from the `episodes.csv` files in `results/`: `main` for the paper's tables, `margin_30` for the 30 kW margin and `backup` for the plant with battery discharge. This page lists the commands that produce the models, that file, and the PDF. Run everything from the repo root.

The results are in the repo and the trained models are a release asset, so you can start at step 3 (evaluation) or step 4 (figures).

## 0. Setup

```bash
uv sync
uv run pytest -q
```

## Trained models

Model files are not tracked by git. The SAC controllers and attackers behind the paper are in `models.zip`, attached to release [v2.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v2.0.0). Download it and unpack it at the repo root, which fills `models/`:

```bash
gh release download v2.0.0 --repo YassWorks/microgrid-fdi-benchmark --pattern models.zip
uv run python -m zipfile -e models.zip .
```

- Each model is two files: `<name>.zip` (the SAC networks) and `<name>_vecnormalize.pkl` (the observation statistics).
- `results/main/provenance.json` lists the SHA-256 hash of every model file under `models_sha256`.
- Skip the download if you train the models yourself (step 1). Retraining is seeded but is not guaranteed to give identical files on another machine, so use the released files to reproduce the saved results exactly.
- The five starting checkpoints `rl_pre_s*` are not in the archive. They are only needed to train the two SAC controllers, and training creates them.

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
    --controllers rule mpc mpc_headroom_20 mpc_robust mpc_robust_05 mpc_robust_20 mpc_misforecast $SAC \
    --attacks noise bias_optimistic bias_pessimistic $ATTACKERS \
    --epsilons 0.05 0.1 0.2
```

The 30 kW margin was evaluated last, after a fix that solves an hour again when the LP solver stalls. It has its own folder, because its provenance names a later commit. The fix only acts in hours that used to stop the run with an error, so it cannot change the other results:

```bash
uv run python -m app.scripts.evaluate --out results/margin_30 --episodes 30 --workers 8 \
    --controllers mpc_headroom_30 \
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
- The output folder holds `episodes.csv` and `provenance.json` (command, commit, config, model hashes, package versions).
- `--append` keeps the scenarios already saved and runs only the missing ones.
- A scenario is deterministic given its seed on one machine. On another machine the solver can pick a different one of several equally cheap plans, so attacked MPC runs can differ in single episodes.
- The first run takes about 30 CPU core hours. Set `OMP_NUM_THREADS=1` so that the workers do not compete for threads.

This writes the file behind the statements on how often a controller imports at the limit and what the batteries do in the hours with shed load:

```bash
uv run python -m app.scripts.shedding_hours --out results/main/shedding_hours.csv \
    --pairs mpc:none mpc_headroom_20:none models/rl_s0:none mpc:models/atk_mpc_robust_r0 \
    rule:bias_pessimistic rule:none models/rl_s1:models/atk_rl_s1_r0 mpc_robust:none
```

## 4. Tables, figures and PDF

```bash
uv run python -m app.scripts.make_figures --results results/main results/margin_30 --out paper/generated
uv run python -m app.scripts.make_figures --results results/backup --out paper/generated/backup
uv run python -m app.scripts.live_screenshot --out paper/figures/live_view.png --controller mpc \
    --attack models/atk_mpc_robust_r0 --epsilon 0.1 --hour 115 --theme light --size 1390 2200 --scale 2
cd paper && tectonic main.tex
```

`live_screenshot` saves the frame of the live renderer shown in the paper: the plain MPC under a learned attack at a 10% budget, in the 115th hour of the episode with seed 1000, in which it sheds 7.2 kWh. It needs no display. The paper shows the upper part of the image.

`make_figures` also writes the files behind the numbers in the text, all in `paper/generated/`:

- `scenario_means.csv`: mean over episodes for every controller, attack and budget.
- `family_summary.csv`: mean, spread over the SAC policies and 95% interval of every controller family, clean and under its costliest attack of each kind.
- `paired_gaps.csv`: differences in total cost between two families over the same test months, with 95% intervals.
- `sac_seeds.csv`: every SAC policy on its own.
- `lost_load_price.csv`: total cost at the reference budget for other prices of lost load.

Two figures are not in the paper: `fig_transfer` (shed load for every attack source and controller family) and `fig_curves` (learning curves on the validation weeks).
