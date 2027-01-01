# Reproduce the paper

Every number, table and figure in the paper comes from `results/main/episodes.csv`. This page lists the commands that produce the models, that file, and the tables and figures. Run everything from the repo root.

The trained models and the results are release assets, so you can start at step 3 (evaluation) or step 4 (tables and figures).

## 0. Setup

```bash
uv sync
uv run pytest -q
```

## Trained models and saved results

Models and results are not tracked by git. Both are attached to release [v1.0.0](https://github.com/YassWorks/microgrid-fdi-benchmark/releases/tag/v1.0.0). Download them and unpack them at the repo root:

```bash
gh release download v1.0.0 --repo YassWorks/microgrid-fdi-benchmark --pattern models.zip --pattern results.zip
uv run python -m zipfile -e models.zip .
uv run python -m zipfile -e results.zip .
```

- `models.zip` fills `models/` with the 6 SAC controllers and 27 attackers behind the paper.
- `results.zip` fills `results/main/` with `episodes.csv`, `provenance.json` and `shedding_hours.csv`. Steps 3 and 4 write to the same folder, so use another `--out` in step 3 to keep the released files for comparison.
- Each model is two files: `<name>.zip` (the SAC networks) and `<name>_vecnormalize.pkl` (the observation statistics).
- `results/main/provenance.json` lists the SHA-256 hash of every model file under `models_sha256`.
- Skip `models.zip` if you train the models yourself (steps 1 and 2). Retraining is seeded but is not guaranteed to give identical files on another machine, so use the released files to reproduce the saved results exactly.
- The three starting checkpoints `rl_pre_s*` are not in the archive. They are only needed to train the two SAC controllers, and step 1 creates them.

Training runs on one CPU thread per process. Start the runs of one step in parallel, one process each. On a 2023 laptop one SAC step takes about 35 ms, so 100000 steps take about one hour.

## 1. Controllers and attackers at the reference budget (epsilon = 0.1)

For each training seed `S` in 0, 1, 2:

```bash
# Attackers against the two planners
uv run python -m app.scripts.train attacker --victim mpc        --out models/atk_mpc_s$S        --seed $S --timesteps 100000
uv run python -m app.scripts.train attacker --victim mpc_robust --out models/atk_mpc_robust_s$S --seed $S --timesteps 100000

# Shared starting point of both SAC controllers: 150000 clean steps
uv run python -m app.scripts.train controller --out models/rl_pre_s$S --seed $S --timesteps 150000

# Plain SAC controller: 100000 more clean steps
uv run python -m app.scripts.train controller --out models/rl_s$S --seed $S --timesteps 100000 --init models/rl_pre_s$S

# Adversarially trained SAC controller: 100000 more steps under attack.
# Its attacker pool holds one attacker trained against the starting point.
uv run python -m app.scripts.train attacker --victim models/rl_pre_s$S --out models/atk_rl_pre_s$S --seed $S --timesteps 100000
uv run python -m app.scripts.train controller --out models/rl_adv_s$S --seed $S --timesteps 100000 \
    --init models/rl_pre_s$S --epsilon 0.1 --attackers models/atk_rl_pre_s$S

# Attackers trained against the two final SAC controllers
uv run python -m app.scripts.train attacker --victim models/rl_s$S     --out models/atk_rl_s$S     --seed $S --timesteps 100000
uv run python -m app.scripts.train attacker --victim models/rl_adv_s$S --out models/atk_rl_adv_s$S --seed $S --timesteps 100000
```

Both SAC controllers have seen 250000 steps, so the hardened one is not simply the better-trained one.

`--init` needs the replay buffer that training writes next to a model (`<path>_replay.pkl`, about 48 MB). Replay buffers are not published, so the two continuation steps need a starting policy trained locally.

## 2. Attackers at other budgets

One attacker per controller at epsilon 0.05 and 0.2 (seed 0), then one more at epsilon 0.2 against the other two seeds of each SAC family, so that every SAC policy faces an attacker trained at the largest budget:

```bash
for E in 05 20; do
  uv run python -m app.scripts.train attacker --victim mpc              --epsilon 0.$E --out models/atk_mpc_e${E}_s0        --timesteps 100000
  uv run python -m app.scripts.train attacker --victim mpc_robust       --epsilon 0.$E --out models/atk_mpc_robust_e${E}_s0 --timesteps 100000
  uv run python -m app.scripts.train attacker --victim models/rl_s0     --epsilon 0.$E --out models/atk_rl_e${E}_s0         --timesteps 100000
  uv run python -m app.scripts.train attacker --victim models/rl_adv_s0 --epsilon 0.$E --out models/atk_rl_adv_e${E}_s0     --timesteps 100000
done

for S in 1 2; do
  uv run python -m app.scripts.train attacker --victim models/rl_s$S     --epsilon 0.20 --out models/atk_rl_e20_s$S     --seed $S --timesteps 100000
  uv run python -m app.scripts.train attacker --victim models/rl_adv_s$S --epsilon 0.20 --out models/atk_rl_adv_e20_s$S --seed $S --timesteps 100000
done
```

## 3. Evaluation

The four paper controllers face every scripted attack and every learned attacker at every budget:

```bash
uv run python -m app.scripts.evaluate --out results/main --episodes 30 --workers 12 \
    --controllers mpc mpc_robust models/rl_s{0,1,2} models/rl_adv_s{0,1,2} \
    --attacks noise bias_optimistic bias_pessimistic \
        models/atk_{mpc,mpc_robust,rl,rl_adv}_s{0,1,2} \
        models/atk_{mpc,mpc_robust,rl,rl_adv}_e{05,20}_s0 \
        models/atk_{rl,rl_adv}_e20_s{1,2} \
        models/atk_rl_pre_s{0,1,2} \
    --epsilons 0.05 0.1 0.2
```

The robust MPC variants built for a 5% and a 20% budget (`mpc_robust_05`, `mpc_robust_20`) are added to the same folder. They face the scripted attacks and the attackers trained against `mpc_robust`:

```bash
uv run python -m app.scripts.evaluate --out results/main --append --episodes 30 --workers 12 \
    --controllers mpc_robust_05 mpc_robust_20 \
    --attacks noise bias_optimistic bias_pessimistic \
        models/atk_mpc_robust_s{0,1,2} models/atk_mpc_robust_e{05,20}_s0 \
    --epsilons 0.05 0.1 0.2
```

- Each scenario runs 30 episodes of 720 hours on test seeds 1000 to 1029.
- The output folder holds `episodes.csv` and `provenance.json` (command, commit, uncommitted code changes, config, model hashes, package versions).
- `--append` keeps the scenarios already saved and runs only the missing ones. The released `results/main` was built this way in several parts while the last attackers were still training; `provenance.json` lists every part under `earlier_runs`.
- A scenario is deterministic given its seed, so a run in one part or in several gives the same rows.
- The full run takes about 8 CPU core hours. Set `OMP_NUM_THREADS=1` so that the workers do not compete for threads.

One more file supports the statements on how controllers shed load: how often each controller imports at the limit, and what the batteries were doing in the hours with shed load.

```bash
uv run python -m app.scripts.shedding_hours --out results/main/shedding_hours.csv --pairs \
    mpc:none mpc_robust:none \
    models/rl_s0:none models/rl_s1:none models/rl_s2:none \
    models/rl_adv_s0:none models/rl_adv_s1:none models/rl_adv_s2:none \
    mpc:noise mpc:bias_optimistic mpc:models/atk_mpc_e20_s0 \
    mpc_robust:bias_pessimistic \
    models/rl_s0:bias_optimistic models/rl_s0:bias_pessimistic \
    models/rl_s0:models/atk_rl_e20_s0 models/rl_s1:models/atk_rl_e20_s1 models/rl_s2:models/atk_rl_e20_s2 \
    models/rl_adv_s0:models/atk_rl_adv_e20_s0 models/rl_adv_s1:models/atk_rl_adv_e20_s1 \
    models/rl_adv_s2:models/atk_rl_adv_e20_s2
```

## 4. Tables and figures

```bash
uv run python -m app.scripts.make_figures --results results/main
uv run python -m app.scripts.live_screenshot --out docs/images/live_view.png --hour 27
```

`make_figures` writes the paper's tables (LaTeX) and figures (PDF and PNG) to `results/main/figures/`. Use `--out` for another folder. The budget figure in the README is a copy of `fig_budget.png`.

`live_screenshot` saves the frame of the live renderer shown in the paper: the plain MPC without attack, hour 27 of the episode with seed 1000. It needs no display.

`make_figures` also writes the data behind them, including `scenario_means.csv` (mean over episodes for every controller, attack and budget) and `family_summary.csv` (mean and spread over the training seeds of each controller family, clean and under its costliest noise, bias, learned and overall attack).
