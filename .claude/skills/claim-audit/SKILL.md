---
name: claim-audit
description: Check the claims in a paper or report section (LaTeX, Markdown, abstract, captions, slides) against this repo's code and saved results, and flag numbers, comparisons and explanations that are wrong, unsupported, stale or stronger than the evidence. Use when asked to verify, fact-check, audit, sanity-check or "is this true" about results text, before finalizing any paper section, when reusing text from the old report draft, and whenever writing a sentence that explains why RL or OR performs the way it does.
argument-hint: "<file or section>"
---

# claim-audit

The simulator and the question are solid, but the experiments were run in a hurry, and the old draft contains confident explanations the code does not support. Read the text the way a hostile reviewer would, and check every claim against the code and the results.

## 1. Collect claims

Read the target text (for the old draft: `git show report:report/<file>`). Number every sentence that does at least one of these:

- states a number (rate, mean, kWh, steps, percent)
- compares (outperforms, more robust, identical, no effect)
- gives a cause (because, due to, driven by, leads to)
- generalizes (always, never, robust, invariant, consistently)
- describes how the system works ("the LP always discharges", "the attacker targets load")
- cites the literature

## 2. Check each claim

Start with the "Known issues" section of the root `CLAUDE.md`; many claims fail right there.

| Claim type | Evidence that counts |
|---|---|
| Mechanism | The code, cited as file:line. Read the function itself, not its name or its docs. |
| Number, comparison | A results file with a provenance record (`eval-run` skill) whose code fingerprint and model hashes match what the claim is about. If none exists, a 3 to 5 seed smoke run can confirm the direction, never the value. |
| Cause | A measurement that isolates the cause (`references/recipes.md`). Test: would the effect disappear if the stated cause were removed? A plausible story is not evidence. |
| Generalization | Enough n plus a test. "No effect" needs the effect size and the attack budget next to it. |
| Literature | The source exists in `docs/resources.md` or the bib and actually says this. Never invent or guess a citation. |

## 3. Verdicts

- VERIFIED: the evidence supports the claim as worded.
- WRONG: the evidence contradicts it.
- UNSUPPORTED: no evidence either way yet.
- STALE: the evidence comes from code or models that changed since (compare provenance fingerprints with the current files).
- OVERCLAIM: the direction holds, but the wording is stronger than the evidence ("robust" from 30 seeds and no test, "identical" for a gap inside the noise, "no effect" under a tiny attack budget).

## 4. Output

First pass, at most 200 words. A numbered list, worst first, non-VERIFIED claims only:

`N. [VERDICT] "short quote" (file:line) - why, one sentence. Fix: an honest rewrite, one line.`

End with one line: "K claims verified, details on request." Keep the evidence ready (commands, outputs, file:line) and expand only the items the user asks about. Do not edit the text unless asked.

## Honest statistics

- Report n with every mean. Report survival as k/n with a 95% Wilson interval when comparing (recipe 5).
- A gap inside one standard error is "no measurable difference", not "identical" or "robust".
- Per-step reward over episodes of different lengths is biased. Compare survivors with survivors.
- Say "significant" only after a named test: Fisher exact for survival, Mann-Whitney U for rewards.
- If a known issue affects a claim, the claim must say which code version it holds for, or wait for the fix.
