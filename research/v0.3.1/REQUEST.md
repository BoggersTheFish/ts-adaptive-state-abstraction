# TSASA v0.3.1 — Adversarial Scientific Review, External Validation and Publication Preparation

You are acting as an independent scientific reviewer, research engineer, statistician and reproducibility auditor.

Your task is to critically evaluate and strengthen the TSASA v0.3 research candidate, then perform a meaningful extension that addresses its most serious remaining limitations.

**Repository:** https://github.com/BoggersTheFish/ts-adaptive-state-abstraction

**Existing branch:** `research/tsasa-v0.3`

**Starting commit:** `f1ae00c`

**Original Zenodo publication:** https://zenodo.org/records/21954123

The previous research cycle reportedly achieved:

- Reproduction of all 80 original PPO correction runs with matching scientific hash.
- Construction of a bounded 300-program memory grammar.
- Separate predictive and control-oriented certification.
- 180 confirmatory trials with exact deterministic replay.
- 24 passing tests.
- 100% terminal success on parity and composed-memory fixtures, compared with approximately 50% for the adapted baseline.
- Abstention by noisy prediction certification, alongside 80.12% reported success under separate control certification.

These are **claims requiring independent inspection**, not conclusions you should uncritically accept.

## Mission

Determine whether TSASA v0.3 provides a statistically valid, scientifically meaningful and genuinely novel research contribution beyond v0.2.

Identify and repair methodological weaknesses, challenge the findings with more demanding experiments, and produce a defensible release candidate.

Do real engineering and experimentation. Do not stop after writing a plan or reviewing documents.

Preserve every original publication artifact and the v0.3 research commit.

Create a new branch named `research/tsasa-v0.3.1-audit`.

## Stage 1 — Hostile scientific audit

Examine the implementation, protocols, mathematical guarantees, results, experimental outputs and manuscript.

Assume that important claims may be wrong.

Investigate:

1. Whether generated candidate programs are genuinely constructed from permitted observations rather than being implicitly supplied with answers.
2. Whether the 300-program search introduces unaccounted multiple testing, selection bias or invalid confidence allocation.
3. Whether development, candidate selection, certification and confirmatory evaluation are properly separated.
4. Whether the episode-regeneration assumptions actually hold for the new experiments.
5. Whether adaptive candidate generation preserves the statistical assumptions of the verifier.
6. Whether prediction and control certification are mathematically justified by their respective scores and confidence procedures.
7. Whether the reported 80.12% is empirical performance, a statistical bound, or something else.
8. Whether the baseline comparisons are genuinely fair in information access, training budget, parameter count and evaluation procedures.
9. Whether any results are dependent on favourable seeds, trivial task construction or hidden information leakage.
10. Whether the paper's novelty claims are supported by existing literature.

Check executable source against mathematical descriptions. Do not accept a theorem simply because its proof appears plausible.

Try to construct counterexamples to the proposed certification guarantees.

For every material issue, provide:
- The precise failure mechanism.
- A minimal reproduction or counterexample where possible.
- Severity and consequences for the paper.
- A tested correction, or a clearly documented unresolved limitation.

Classify findings as confirmed defects, potential weaknesses, or unsupported concerns.

## Stage 2 — Independent experimental challenge

Perform fresh experiments with new random seeds and independently generated test instances, not merely deterministic replays of the original confirmatory trials.

Prioritise:

### Generalisation beyond memorised fixtures

Generate held-out parity, delayed-memory, composed-memory and irrelevant-feature tasks with parameter values and variations not used during development.

Increase difficulty along controlled dimensions:
- Memory horizon.
- Required memory bits.
- Observation noise.
- Distractor features.
- Regime switching.
- Candidate search complexity.

Look for conditions where the existing method fails.

Quantify performance deterioration rather than hiding it.

### A genuinely external benchmark

Select **one additional well-established partially observable benchmark**, preferably from POBAX or another independently maintained research implementation.

First inspect existing TSASA benchmarks to avoid merely relabelling an existing task.

If a new environment is infeasible, substantially strengthen the existing secondary RockSample experiment with independent seeds and appropriately powered comparisons, clearly identifying it as expanded validation rather than a new benchmark.

Compare against suitable memoryless, recurrent and oracle or approximate-belief baselines where appropriate.

Use comparable training and evaluation conditions, while documenting genuine architectural differences.

Do not make the experiment artificially easy for TSASA.

Record failures honestly.

### Statistical robustness

Investigate sample efficiency, uncertainty, false certification, abstention frequency and sensitivity to hyperparameters.

Include confidence intervals or other suitable uncertainty measures, distinguishing them from the verifier's formal guarantees.

Use multiple independent seeds where feasible.

Pre-register a fresh confirmatory protocol before inspecting confirmatory outcomes.

Never repeatedly tune against the final holdout and continue calling it confirmatory.

## Stage 3 — Improve the actual method

Based on the audit, implement the smallest meaningful improvements.

Potential targets:

- Correct candidate-family confidence allocation.
- Better separation of candidate discovery and held-out certification.
- Robust control-aware selection.
- Reduced false repairs.
- Improved abstention calibration.
- More efficient interpretable program search.
- Better performance under noisy or changing observations.

Choose improvements according to empirical evidence, not architectural ambition.

Do not add neural networks, orchestration frameworks, complex dependency graphs or redundant abstractions unless they are demonstrably necessary.

All changes must be independently testable and easy to debug.

If a mathematical guarantee cannot be preserved, revise the claim rather than concealing the limitation.

## Stage 4 — Reproduce and verify

Run the relevant original and new tests.

Preserve original v0.1 failure evidence, v0.2 certification and v0.3 results without modifying their published or frozen artifacts.

For all new experiments:

- Record seeds, configurations, dependencies and environment versions.
- Record resource usage and experimental budgets.
- Preserve raw per-trial outputs.
- Generate summary statistics directly from raw outputs.
- Add falsification and negative-control tests.
- Verify receipt and evidence integrity.
- Validate scientific hashes and reproducibility.
- Include at least one explicit test that should fail when a critical assumption is violated.

Clearly distinguish exact replay, fresh statistical replication and independent implementation replication. None of these terms are interchangeable.

## Stage 5 — Novelty and publication audit

Conduct a rigorous literature comparison using authoritative primary sources wherever network access allows.

Investigate whether the supposed contributions already exist in:
- Predictive state representations.
- Finite-memory POMDP controllers.
- Program synthesis and program induction.
- State abstraction and bisimulation.
- Adaptive confidence sequences.
- Control-aware representation learning.
- Partially observable reinforcement learning.

Verify bibliographic metadata, publication dates, DOI information and citations when accessible.

Never invent citations or claim external verification when network policy prevents it.

Determine the strongest novel contribution that survives scrutiny.

Rewrite the paper around that actual contribution, not the original aspirational research objective.

Ensure the title, abstract, methodology, theoretical claims, empirical results, limitations and conclusions all accurately reflect the evidence.

Treat limitations and negative results as publishable scientific information.

Prepare a coherent manuscript, reproducibility package, release manifest, citation metadata and proposed Zenodo version description.

## Stage 6 — Final adversarial assessment

Perform a second review of the revised research as though you were an independent peer reviewer trying to reject it.

Answer:

1. Is the statistical reasoning valid?
2. Does the implementation match the stated algorithms?
3. Is there a meaningful contribution beyond the prior release?
4. Do independent experimental results support that contribution?
5. Are the baselines sufficiently strong?
6. Are the conclusions appropriately narrow?
7. Can another researcher reproduce the experiments?
8. What would the strongest reviewer objection be?
9. What additional experiment would most change confidence in the conclusion?
10. Is this actually ready to publish?

Issue one of three verdicts:

**READY:** Scientifically defensible, with all material tests and documentation complete.

**CONDITIONAL:** Meaningful evidence exists, but specific remaining issues need resolution.

**NOT READY:** Methodological or empirical weaknesses prevent publication.

Do not give a favourable verdict to satisfy the user.

## Required deliverables

Within `research/v0.3.1/`, produce:

- `SCIENTIFIC_AUDIT.md`
- `COUNTEREXAMPLES.md`
- `EXTERNAL_VALIDATION.md`
- `STATISTICAL_REVIEW.md`
- `NOVELTY_REVIEW.md`
- `EXPERIMENT_RESULTS.md`
- `REPRODUCTION_REPORT.md`
- `PUBLICATION_READINESS.md`
- `PR_SUMMARY.md`

Additionally provide the updated implementation, tests, experimental evidence, research manuscript source, rendered PDF where toolchain support allows, and candidate release archive.

Prefer a smaller complete and scientifically defensible investigation over a broad collection of partially completed experiments.

Commit all validated work to `research/tsasa-v0.3.1-audit`.

If authenticated GitHub push access is available, push the research branch and provide the branch URL. Do not merge into main.

Do not create a Zenodo publication, alter existing releases or make any public release without explicit approval.

## Working principles

**Scientific integrity over impressive results.**

**Simplicity over unnecessary engineering.**

**Empirical discovery over confirmation bias.**

**Reproducibility over presentation.**

**Correct negative findings over fabricated positive conclusions.**

Make meaningful progress autonomously through implementation, testing, experimentation and documentation. Do not stop at planning.

Your final response must identify what you challenged, what failed, what survived, what changed, and whether the scientific evidence genuinely warrants another Zenodo publication.