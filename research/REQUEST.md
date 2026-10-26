# TSASA — Next Research Cycle

You are the lead research engineer and scientific investigator for TS Adaptive State Abstraction (TSASA).

Your task is to take an existing, published research artifact, independently audit and reproduce it, identify its strongest unresolved scientific questions, and implement a meaningful research extension suitable for a potential new Zenodo publication.

**Repository:** https://github.com/BoggersTheFish/ts-adaptive-state-abstraction

**Original publication:** https://zenodo.org/records/21954123

**Working branch:** `research/tsasa-v0.3`

## Core objective

Move from **verifier-governed selection of predefined state abstractions** toward **verifier-governed construction, evaluation and adaptation of compact state abstractions under partial observability**.

This is a research objective, not a predetermined successful conclusion. Investigate whether the extension actually works, and report failures faithfully.

Prioritise meaningful scientific improvements over adding code.

## Engineering philosophy

Simple by default. Complex by necessity. Observable by design.

- Prefer readable Python, explicit interfaces and small modules.
- Extend working components rather than rebuilding everything.
- Avoid unnecessary frameworks, orchestration, agent systems and elaborate abstractions.
- Make individual experiments independently runnable and debuggable.
- Every important result must have a reproducible configuration, random seed, output and verification trail.
- Do not mistake architectural sophistication for scientific progress.

## Phase 1 — Clone, inspect and reproduce

1. Clone the GitHub repository and create the working branch.
2. Inspect the complete source, paper, frozen protocols, experiments, claims, statistical guarantees and dependencies.
3. Reproduce the existing validation suite where feasible.
4. Verify the original failed sealed experiment remains a valid recorded failure.
5. Verify the independently corrected v0.2 result and its scientific hash.
6. Identify implementation weaknesses, statistical limitations, methodological gaps and opportunities for extension.

Do not overwrite or retrospectively alter any original published results, protocols, hashes or receipts.

Create `research/BASELINE_AUDIT.md`, distinguishing verified facts, unverified claims, identified weaknesses and reproduction blockers.

## Phase 2 — Identify the strongest extension

Investigate these research directions in priority order.

### A. Constructing candidate state programs

The current artifact relies on a finite, declared family of history programs.

Explore a small, interpretable grammar for generating new state representations from accessible observation-action histories.

Potential operations include:
- Remembering selected historical observations.
- Tracking bounded elapsed time.
- Maintaining small counters or event flags.
- Combining compact memory features.
- Splitting or merging observer-facing state categories.

Start with bounded enumeration or simple heuristic search, not an unnecessarily large neural architecture.

Investigate whether newly generated candidate programs can outperform or improve upon the existing declared candidate family.

Clearly distinguish generating a candidate from certifying it.

### B. Control-aware abstraction selection

Investigate the mismatch between predictive accuracy and downstream policy performance.

The original RockSample results suggest that the cheapest prediction-improving abstraction need not maximise reward.

Compare prediction-based selection with carefully defined control-aware criteria.

Measure:
- Prediction loss.
- Episode return or task success.
- Representation complexity and memory cost.
- Verification cost and sample efficiency.
- Robustness across independent seeds.

Do not assume that adding a control-aware metric preserves the original statistical guarantee. Establish a valid contract or label the new method exploratory.

### C. Adaptation and robustness

Stress-test the existing repair/retain/wait mechanism.

Investigate:
- Increasing observation noise.
- Changing observation mappings.
- Changing memory requirements.
- Environmental regime switches.
- Irrelevant or misleading historical features.
- Insufficient verification evidence.

Measure false repairs, unnecessary memory retention, valid abstentions, restoration accuracy and adaptation delay.

Explicitly examine conditions in which the verifier cannot legitimately certify a change.

### D. Benchmark generalisation

Retain Simple Chain, T-Maze and RockSample.

Add a limited number of additional controlled tasks or variants that expose genuinely different memory requirements, provided this remains computationally practical.

Use genuinely independent held-out experiments.

Do not claim general POMDP competence from a small benchmark suite.

## Phase 3 — Scientific protocol

Before running any new confirmatory experiment:

1. Define a falsifiable research question.
2. Specify hypotheses, metrics, baseline methods, seeds, statistical tests and acceptance criteria.
3. Separate development data from confirmatory evaluation data.
4. Freeze the confirmatory protocol and record its hash.
5. Document compute budgets and stopping rules.
6. Verify that candidate construction does not leak evaluation information into certification.
7. Audit the assumptions underlying any confidence guarantee.

Candidate discovery must not invalidate the original theorem's requirements concerning predictable selection, independent regenerated episodes, bounded scores and declared complexity allocation.

If an extension requires a new theorem, state the necessary assumptions and provide a defensible derivation or explicitly acknowledge that the guarantee is not established.

Compare relevant prior literature, including predictive state representations, program induction, finite-state POMDP controllers, state-abstraction selection and modern partially observable reinforcement learning.

Do not invent mathematical guarantees, citations or novel contributions.

## Phase 4 — Implementation and experimentation

Implement the smallest coherent extension that tests the strongest hypothesis.

Preserve the existing verification and provenance architecture where possible.

Provide:
- Unit and integration tests.
- Small deterministic smoke tests.
- Explicit random seeds.
- Configurable experiment budgets.
- Fair comparison baselines.
- Machine-readable result files.
- Evidence manifests and tamper checks.
- Reproducible figures and tables.

Begin with inexpensive experiments. Scale only when preliminary evidence justifies it.

If Cloud execution lacks the dependencies, hardware or compute needed for full evaluation, perform everything feasible, document the blocker precisely and supply exact reproduction commands. Never substitute fabricated or simulated results presented as genuine experimental outcomes.

Record both successes and failures.

## Phase 5 — Research paper and potential publication

Prepare a scientifically defensible manuscript extending the original research.

Suggested working title:

**From Certified Selection to Certified Construction: Adaptive State Programs under Partial Observability**

Adjust the title if actual findings support a narrower contribution.

Include:
- Abstract and precise research question.
- Theoretical framework and assumptions.
- Algorithms and implementation details.
- Experimental methodology.
- Baseline comparisons.
- Results with uncertainty and seed-level variation.
- Ablations and failure cases.
- Comparison with prior work.
- Limitations, threats to validity and future research.
- Reproduction instructions.

Clearly separate results inherited from v0.2 from new experimental findings.

Prepare a release-ready artifact with updated README, paper source, rendered PDF if available, experiment configurations, result files, checksums, citations and Zenodo metadata.

Do not publish to Zenodo, create a final release, or modify the original published version without explicit approval.

## Final deliverables

Create:

- `research/BASELINE_AUDIT.md`
- `research/RESEARCH_PLAN.md`
- `research/EXPERIMENT_RESULTS.md`
- `research/NOVELTY_ASSESSMENT.md`
- `research/RELEASE_READINESS.md`

And the corresponding implementation, tests, experimental artifacts and manuscript changes.

At completion:

1. Explain what genuinely changed.
2. Identify exactly which claims the evidence supports.
3. Report what failed and why.
4. Show which tests and experiments actually ran.
5. Distinguish reproduced results from newly established findings.
6. Identify remaining blockers to publication.
7. Commit the work to the research branch and provide a clear pull-request-ready summary.

**Work autonomously through the available phases. Do not stop at planning or documentation. Implement and test the best feasible scientific extension, while keeping the system straightforward enough for another engineer or AI model to debug without reconstructing an unnecessarily complex architecture.**

The objective is not a larger codebase. It is a stronger, more generalisable and independently auditable scientific contribution.