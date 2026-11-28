# Reproduce the paper

Every number, table and figure in the paper comes from `results/main/episodes.csv`. This page lists the commands that produce the models, that file, and the PDF. Run everything from the repo root.

The trained models and the results are in the repo, so you can start at step 3 (evaluation) or step 4 (figures).

## 0. Setup

```bash
uv sync
uv run pytest -q
```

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

## 2. Attackers at other budgets

One attacker per controller at epsilon 0.05 and 0.2 (seed 0):

```bash
for E in 05 20; do
  uv run python -m app.scripts.train attacker --victim mpc              --epsilon 0.$E --out models/atk_mpc_e${E}_s0        --timesteps 100000
  uv run python -m app.scripts.train attacker --victim mpc_robust       --epsilon 0.$E --out models/atk_mpc_robust_e${E}_s0 --timesteps 100000
  uv run python -m app.scripts.train attacker --victim models/rl_s0     --epsilon 0.$E --out models/atk_rl_e${E}_s0         --timesteps 100000
  uv run python -m app.scripts.train attacker --victim models/rl_adv_s0 --epsilon 0.$E --out models/atk_rl_adv_e${E}_s0     --timesteps 100000
done
```

## 3. Evaluation

REPRODUCE_EVAL_PLACEHOLDER

Each scenario runs 30 episodes of 720 hours on test seeds 1000 to 1029. The output folder holds `episodes.csv` and `provenance.json` (command, commit, config, model hashes, package versions).

## 4. Tables, figures and PDF

```bash
uv run python -m app.scripts.make_figures --results results/main --out paper/generated
cd paper && tectonic main.tex
```

`make_figures` also writes two files behind the tables and figures: `paper/generated/scenario_means.csv` (mean over episodes for every controller, attack and budget) and `paper/generated/family_summary.csv` (mean and spread over the training seeds of each controller family, clean and under its costliest noise, bias, learned and overall attack).
