---
name: eval-run
description: Run the RL vs OR (deterministic LP) evaluation, clean and attacked, and save a provenance record so every resulting number can be cited and reproduced. Use whenever the user wants results, numbers, a comparison table, survival rates, rewards, plots data, "re-run the evaluation", "get fresh numbers for the paper", "how does RL compare to OR now", or after any change to the env, reward, solver, attacker or models when numbers need refreshing. Prefer this over calling the evaluation script ad hoc.
argument-hint: "[episodes or explicit seeds]"
---

# eval-run

Produce the 2x2 results (RL / OR x clean / attacked) in a form the paper can cite. The script does the evaluation. This skill adds the parts that make a number trustworthy: a pre-flight check, a fixed seed list, and a provenance record next to the output.

## 1. Pre-flight

Check, then say in one line each what you found:

- Known issues: read the "Known issues" section of the root `CLAUDE.md`. For each one, check whether the current code still has it (open the cited lines). A run with an open issue is still useful, but its results must carry that caveat.
- Live config: `app/src/config/components.yml`. Note the EMS model, the attacker model, `max_delta` and `k_history`. Every model and `_vecnormalize.pkl` path it names must exist.
- Git state: `git status --short`. Uncommitted changes in `app/` mean the results describe code that is not in any commit. That is allowed for exploration, never for a paper number. Say which it is.

## 2. Run

From the repo root (about 10 s for 2 seeds, a few minutes for 30):

```
uv run python -m app.scripts.evaluate_attack_robustness --seeds <seeds> --output-dir reports/attack_robustness
```

- Seeds: paper numbers use the same explicit list every time, `--seeds $(seq 0 29)` (30 seeds), so runs compare one-to-one. For a quick direction check use 3 to 5 seeds, and label the result "smoke run".
- Attacked scenarios vary slightly between reruns with the same seeds (known issue "Attacked runs do not repeat exactly" in `CLAUDE.md`). Cite the saved file, never a re-run from memory.
- The script runs all four scenarios with the same seeds and prints the tables. Outputs: `<run>.json`, `<run>_episodes.csv`, `<run>_aggregates.csv`.
- Evaluation is inference only, so the CPU env from `uv run` is enough.

## 3. Record provenance

Right after the run, with the exact command you used:

```
uv run python .claude/skills/eval-run/scripts/provenance.py reports/attack_robustness/<run>.json --command "<exact command>"
```

This writes `<run>.provenance.json`: git commit and dirty files, config content and hash, sha256 of each model file, hashes of the source files that shape results, settings, torch build (CPU or CUDA) and package versions.

## 4. Report

Keep it short:

- First line: run name, seed count, smoke run or paper run.
- The scenario table the script printed, trimmed to: survival (k/n episodes reaching 720 steps), mean steps, mean reward ± std, mean blackout kWh, final balance.
- One line per open known issue that affects these numbers.
- Paths of the 4 output files.

## Rules

- Never edit a results file by hand, and never mix rows from runs with different provenance in one table.
- Report n next to every mean. Write survival as k/n, not only as a percent.
- Ignore the script's "Synthesis" lines. They are fixed heuristics over the table, not findings.
- The "Mean reward" column averages per-step means of episodes with very different lengths. Do not compare it across controllers whose survival differs; compare survivors with survivors, or report total reward with steps.
- Results are evidence, not conclusions. Do not explain a difference ("OR fails because...") here. That needs a measurement; see the `claim-audit` skill.
- Ask before committing anything under `reports/`.
