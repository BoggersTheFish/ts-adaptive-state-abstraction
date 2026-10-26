# Bounded state-program construction: research plan

## Design and choices (26 October 2026)
Question: can a bounded, interpretable program grammar recover useful compact
memory beyond an initial-cue/lag family, while independent episode evidence
continues to govern installation?

Alternatives: unrestricted induction has a much larger search and audit burden;
control-only selection leaves the missing program-construction mechanism intact.
We choose bounded enumeration, a proposal-only shortlist, and two separately
priced probes (Brier gain and terminal policy gain). This is the investigator's
choice under the user's instruction to work autonomously.

Implement under `research/` without changing ANY inherited release file. Keep
Simple Chain, T-Maze and RockSample via baseline replay; new tasks are explicit
controlled memory fixtures, not new POBAX benchmarks. No new PPO claim follows
from a fitted terminal decision rule.

Grammar: 3 public features, 8 unary operators (initial, last nonzero, positive
parity, at-least-two-positive, lags 1/2/4/11), and pairwise XOR of distinct atoms.
24 atoms, 276 pairs; 8-bit atom and 17-bit composition prices. Also compare
initial full vector and all 16 fixed lags, 8 bits each. Reserve both probes over
the full family, even when only five proposal-ranked grammar programs are tested.
Declared-family codes are experiment-specific: this is an adapted baseline,
not a new result on the original POBAX family.

Train reward tables and choose five grammar candidates on proposal episodes only;
freeze programs, heads, policies and shortlist digest BEFORE drawing verification.
Use a third independent stream for final policy evaluation. Scores are paired,
episode-level and bounded [-1,1]. Reuse the original confidence gate, allocating
error over TWO probes and all family members; additionally divide delta across
all confirmatory seed/scenario runs. No post-hoc promotion of exploratory runs.

## Implementation plan

Goal: a small auditable construction experiment with honest abstention.
Architecture: NumPy history interpreter, regenerated terminal-choice simulator,
fixed reward tables, original TSASA verifier and receipts. Python 3.12, NumPy.
Spec: the user request archived as `research/REQUEST.md`.

Constraints: preserve published artifacts; seeds disjoint across phases;
no publication; no neural architecture; bounded fixed compute.
Review focus: zero-event histories, misleading features, insufficient evidence,
noise destroying identifiability, and tampered evidence/configurations.

- [x] Task 1: audit original source and integrity; reproduce all 8 baseline tests,
  deterministic core, and attempt the 80-run PPO correction. Record exact exits.
- [x] Task 2: test-first `research/construction.py`: `Program`, `grammar`,
  `encode`, `sample`, `fit`, `evaluate`, `run_trial`; test streaming semantics,
  prefix mass, information boundary, independent seeds, null and small budgets.
- [x] Task 3: `research/run.py`: development execution, then freeze JSON protocol
  plus SHA-256 and commit before confirmatory runs. Save rows, seed-level metrics,
  shortlist receipts, confidence estimates, sample costs and manifest.
- [x] Task 4: aggregate paired effects with seed-level uncertainty and exact
  sign tests, render figures/tables; independently verify hashes and tamper tests.
- [x] Task 5: audit, novelty, results, readiness, reproduction README, manuscript
  source/PDF and proposed Zenodo metadata. Review and commit research branch.

## Compute and stopping
Four effective CPU cores, 32 GiB memory. Baseline full correction is sequential
80 x 1M steps; no reruns of individual seeds to select success. New development
uses two seeds and 2,048 verification episodes; confirmatory settings are frozen
only after development. Confirmatory runs execute every declared seed/scenario
once, without efficacy-based stopping. Gate checkpoints may stop a candidate's
certificate, but final metrics use all declared data. Wall time is descriptive.

## Progress / rulings
Baseline: dependency install succeeded (Python 3.12.14 differs by patch from
3.12.13); all 8 original tests and 4 deterministic scientific replays passed.
Ruling: all new files live under research/ — keeps inherited release inventory
valid and original manuscript, protocol, results and hashes untouched.
Ruling: no additional design approval round — explicit autonomous execution
instruction supplies authorization. No subagents for implementation.

Completion: 8 inherited tests, 16 extension tests, 4 original deterministic core
replays, full 80-job PPO scientific replay, full 180-trial construction replay,
original/research inventory checks, semantic tamper tests and manuscript PDF
build completed. Primary gates passed; noisy prediction-based selection failed
to certify, while separate control authority succeeded. All findings retained.
Independent code review addressed; no inherited file was modified. External
Zenodo/citation verification and author/scientific review remain blockers.
