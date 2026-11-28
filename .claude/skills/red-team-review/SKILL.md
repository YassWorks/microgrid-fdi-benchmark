---
name: red-team-review
description: Adversarial correctness and consistency review of a branch, PR, diff or file in this repo. Traces every candidate finding through the code before reporting it, reports tersely, then offers to fix. Use on "review this", "red team this", "find bugs", "any inconsistencies", "audit this diff", "check before I merge", and before merging any change to the env, costs, MPC, attackers, RL training, evaluation or config.yml.
argument-hint: "[branch, PR number, or path]"
---

# Red-team review

Find real defects, not admire the code. Assume something is wrong. Every finding must be traced through the code and shown to be reachable before it is reported. In this repo, a bug rarely crashes: it quietly changes the numbers in the paper. Judge findings by that.

## 0. Establish the change

- Branch or working tree: `git diff main...HEAD` plus `git diff` for uncommitted work. PR: `gh pr diff N` and `gh pr view N`.
- Match the diff against `references/tripwires.md`. Each tripped wire names a deep check; run them. When several trip, run them as parallel subagents that return findings with file:line.

## What to hunt for (priority order)

1. Asymmetries, the highest-yield category here. Compare the change against its siblings:
    - plant vs planner: `MicrogridSystem.step` charges a cost and enforces limits; `MPCEMS._build_model` mirrors them by hand. Same balance, same cost terms, same battery formulas?
    - plant vs forecast: each component's `advance` and `observe` against its `forecast`.
    - training vs inference: `ControlEnv` and `RLEMS` both go through `battery_action`; `AttackEnv` and `RLAttacker` both go through `BaseAttacker.perturb`.
    - RL vs MPC: do both see the same observation, the same attack, the same seeds and the same cost? A fix applied to one controller only is a fairness bug in the comparison.
    - observation space vs observation dict: `observation_spec`, `_build_observation_space` and what `observe` returns, in `ObsCodec` order.
    - units across a boundary: kW vs kWh, state of charge as a fraction vs energy in kWh, absolute hour vs hour of day, $ per hour vs $ per day.
    - sign convention: battery > 0 discharge, grid > 0 import. A flipped sign often passes tests that only check magnitudes.
    - clean vs attacked: the attacker changes the returned observation only. `true_observation` and the plant must be untouched.
2. Correctness bugs: wrong conditions, off-by-one on the episode horizon or the 24-hour cycle, state not reset between episodes (AR(1) processes, battery charge, attacker RNG), random draws that depend on the action or the attacker, hand-computed LP column and row indices.
3. Result validity: does the change make previously reported numbers stale (costs, physics, models, evaluation metrics)? Say so explicitly.

## How deep to go

For every candidate finding, before it earns a place in the report:

- Trace it. Open both sides of the boundary and follow the value from where it enters to where it is used. Do not report "could be wrong" without the path that makes it wrong.
- Reproduce it when cheap. The env runs in seconds; a 10-line script that shows the wrong value beats an argument (`uv run python - <<'EOF'` from the repo root).
- New vs pre-existing: if the defect predates the diff, say so, and say whether the change makes it newly reachable or worse.
- Bug vs intent: check docs, docstrings and tests. If the behavior is documented as deliberate, frame it as "confirm intended".
- Gather the evidence now (file:line, failing input, wrong output, one-line repro) even though the first report won't print it.

Prefer a handful of confirmed findings over a long list of smells.

## How to report

First report, short so it can be triaged fast:

- A plain numbered list, in the order found.
- One or two sentences per issue: what is wrong, where (file:line), and its impact on results or behavior. No code blocks, no repro steps, no fix yet.
- End by inviting questions on any item, then expand only the ones picked, using the evidence already gathered.

## After the report

- Fix low-risk, unambiguous, mechanical issues right away (a typo, a missing reset with one obvious form, a doc line that contradicts the code), then say what was fixed and run `uv run pytest -q`.
- Do not auto-fix anything that changes results, the costs, the physics, a model's input layout, or the RL-vs-MPC comparison. List those and wait.
- If nothing is clearly safe, say so.

## Scope

Review the diff and everything it touches, including code just outside it that the change now depends on. A finding in unchanged code is in scope when the change makes it matter; label it pre-existing.
