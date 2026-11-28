---
name: claim-audit
description: Check the claims in a paper or report section (LaTeX, Markdown, abstract, captions, slides) against this repo's code and saved results, and flag numbers, comparisons and explanations that are wrong, unsupported, stale or stronger than the evidence. Use when asked to verify, fact-check, audit, sanity-check or "is this true" about results text, before finalizing any paper section, and whenever writing a sentence that explains why the RL or the MPC controller performs the way it does.
argument-hint: "<file or section>"
---

# claim-audit

Read the text the way a hostile reviewer would, and check every claim against the code and the saved results. A confident explanation is not evidence.

## 1. Collect claims

Read the target text. Number every sentence that does at least one of these:

- states a number (cost, kWh, hours, percent, count)
- compares (outperforms, more robust, identical, no effect)
- gives a cause (because, due to, driven by, leads to)
- generalizes (always, never, robust, guaranteed, consistently)
- describes how the system works ("the planner charges at the import limit", "the attacker targets load")
- cites the literature

## 2. Check each claim

| Claim type | Evidence that counts |
|---|---|
| Mechanism | The code, cited as file:line. Read the function itself, not its name or its docs. |
| Number, comparison | A `results/<run>/episodes.csv` with its `provenance.json` (`eval-run` skill) whose commit, config and model hashes match what the claim is about. If none exists, a 3 to 5 seed smoke run can confirm the direction, never the value. |
| Cause | A measurement that isolates the cause (`references/recipes.md`). Test: would the effect disappear if the stated cause were removed? A plausible story is not evidence. |
| Generalization | Enough n plus a test. "No effect" needs the effect size and the attack budget next to it. "Guaranteed" needs the condition under which the guarantee holds. |
| Literature | The source is in `paper/references.bib` and actually says this. Never invent or guess a citation. |

## 3. Verdicts

- VERIFIED: the evidence supports the claim as worded.
- WRONG: the evidence contradicts it.
- UNSUPPORTED: no evidence either way yet.
- STALE: the evidence comes from code, config or models that changed since (compare `provenance.json` with the current commit and model hashes).
- OVERCLAIM: the direction holds, but the wording is stronger than the evidence ("robust" with no test, "identical" for a gap inside the noise, "no effect" under one attack budget, "RL" from one training seed).

## 4. Output

First pass, at most 200 words. A numbered list, worst first, non-VERIFIED claims only:

`N. [VERDICT] "short quote" (file:line) - why, one sentence. Fix: an honest rewrite, one line.`

End with one line: "K claims verified, details on request." Keep the evidence ready (commands, outputs, file:line) and expand only the items the user asks about. Do not edit the text unless asked.

## Honest statistics

- Report n with every mean, and say what n counts (episodes, training seeds, or both).
- Scenarios share seeds. Compare per seed and give a confidence interval on the mean difference (recipe 1).
- A confidence interval that contains 0 is "no measurable difference", not "identical" or "robust".
- An RL result is a result for the training seeds that were run. Report the spread across them (recipe 5).
- A learned attacker gives a lower bound on the worst case: a stronger attacker may exist. Never write "worst case" for a learned attack without that caveat.
- Unserved energy is zero in most hours and large in a few. Report the mean with n, and the share of episodes above zero.
