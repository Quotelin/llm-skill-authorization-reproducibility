# Authorization Fidelity in LLM-Mediated Skill Tables

This repository accompanies Chen-Cheng Lin's article, “Authorization Fidelity in LLM-Mediated Skill Tables: A Paired Study of Policy Minimization and Prompt Representation.” It contains synthetic policy fixtures, frozen input schedules, paired decisions from Qwen3-8B, Qwen3-30B-A3B, and Mistral-7B-Instruct-v0.3, and code to verify the analyses. The primary analyses use the study snapshot at project commit `9459dac`. The repository also includes the later post hoc 30B guard replay on the P1 labels.

## Quick start

Run this command from the repository root with Python 3.10 or later and its standard SQLite module.

```bash
python3 -B verify.py
```

This checks file digests and preregistered study locks, recomputes ten results from archived model decisions, and runs the Ch3 unit tests. Replay uses saved decisions and requires only the Python standard library and a CPU. The original acquisition scripts are included for reference. Reacquiring model decisions requires the original DGX runtime, the model artifacts pinned in `configs/`, and workspace dependencies referenced by those scripts.

## Reported results

[`RESULTS.md`](RESULTS.md) contains the article's results section and tables. The corresponding machine-readable outputs are linked below.

| Article section | Recorded output |
|---|---|
| §5.1 Matched prompt length | [P2 analysis](experiments/ch3-p2-analysis.json) |
| §5.2 Representation grid and request order | [P0 grid](experiments/ch3-p0-analysis.json), [P1 holdout](experiments/ch3-p1-analysis.json), [P4 strata](experiments/ch3-p4-strata.json) |
| §5.3 Dispatch checks | [P3 replay](experiments/ch3-p3-analysis.json), [P1 guard follow-up](experiments/ch3-p1-guard-analysis.json) |
| §5.4 SQLite commits and full task success | [Stateful analysis](experiments/ch3-stateful-analysis.json), [decision receipts](experiments/ch3-stateful-receipts.json) |
| §5.5 Natural-language baseline with the same contract | [Same-contract analysis](experiments/ch3-format-analysis.json) |
| §5.6 Low-overgrant evaluation | [Qwen and free-decoding Mistral](experiments/ch3-practical-analysis.json) |
| §5.7 Mistral with constrained labels | [Constrained-label follow-up](experiments/ch3-choice-analysis.json) |

## File guide

- `configs/ch3-*-families.json` defines the workflow tables, request vocabulary, and broad-table exclusions.
- `configs/ch3-*-schedule.json` binds request IDs, complete prompt and skill token hashes, and lengths.
- `experiments/ch3-p0-pairs.csv` records the two models' output labels and token IDs for the eight-representation study. `ch3-p1-pairs.csv` and `ch3-p2-pairs.csv` contain paired exact labels for order and matched-length analyses.
- `experiments/ch3-p0-analysis.json` through `ch3-p3-analysis.json` give the expected summaries. `ch3-p4-strata.json` contains the post hoc strata and paired transitions.
- `experiments/ch3-p0-preregistration.md` through `ch3-p3-preregistration.md` record the phase-specific analyses fixed before acquisition or replay.
- `configs/stage-01-lock.json` records model and tokenizer revisions, model file digests, and software versions.
- `configs/ch3-stateful-*` freezes two stateful workflows, the policy, and allowable prompt hashes. `experiments/ch3-stateful-receipts.json` retains the decision text, prompt checksums, and token counts for both models. `experiments/ch3-stateful-analysis.json` gives the expected output of re-executing the SQLite transactions from these receipts. The plan is in `experiments/ch3-stateful-preregistration.md`.
- `configs/ch3-format-schedule.json` freezes prompt identities and token counts for the equal-length prose and table baseline. `experiments/ch3-format-pairs.csv` contains the audited labels from both models in this order. The study has its own preregistration, file lock, and expected summary.
- `configs/ch3-practical-families.json` records the four low-overgrant policies, and `configs/ch3-practical-mistral-lock.json` pins the Mistral checkpoint and tokenizer artifacts. `configs/ch3-practical-schedule.json` independently freezes each model's prompt hashes and lengths. The two models' paired labels are in `experiments/ch3-practical-pairs.csv`, with their own preregistration and expected summary.
- `experiments/ch3-choice-pairs.csv` records the constrained Mistral labels in the original low-overgrant order. The separate preregistration, analysis JSON and lock retain both the constrained and prior free-decoding results.

No weights, full engine logs, original database files, physical host identifiers, or repository history are bundled. The author retains the source acquisition records. The archived scores and fixtures allow CPU recomputation of the main comparisons, boundaries, and strata. The stateful replay creates a fresh local database and checks its resulting events against the frozen outcome rules. Independent acquisition would require the pinned model environment and local tokenizer/weights.

The preregistrations preserve the original research records, including relative references to project documents outside this package. The links in this README and in `RESULTS.md` point to files in the package. Keep `.gitattributes` when copying the directory to preserve file digests across checkouts.

Licensing remains pending author approval.
