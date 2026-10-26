# Experiment results — 26 October 2026

## New evidence
180 declared seed/scenario runs completed: 20 held-out seeds, nine controlled
memory tasks. Each standard run used 2,048 proposal, 32,768 verification and
8,192 final evaluation episodes; scarce runs used only 64 verification episodes.
All were run once, without seed replacement or efficacy-based experiment stopping.
Protocol SHA-256: `2b4c209d675523eaf0419c45165b76a1776ad7b24fc6265b40c1629743a2f686`.
Experiment scientific SHA-256: `49813c8445ece3b2213223509b5164caaa095f673b04c36f65d22c72d88ce53f` (timings stored separately).
Freeze commit: `47eaa18`; source bindings are embedded in the protocol.

| Scenario | Constructed prediction | Declared prediction | Constructed control | Declared control | Difference (seed SD) | Prediction repairs |
|---|---:|---:|---:|---:|---:|---:|
| initial | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 (0.0000) | 20/20 |
| last | 1.0000 | 0.4982 | 1.0000 | 0.6483 | 0.5018 (0.0042) | 20/20 |
| parity | 1.0000 | 0.5003 | 1.0000 | 0.5003 | 0.4997 (0.0056) | 20/20 |
| xor | 1.0000 | 0.4983 | 1.0000 | 0.4983 | 0.5017 (0.0052) | 20/20 |
| noisy | 0.4989 | 0.4989 | 0.8012 | 0.4989 | 0.0000 (0.0000) | 0/20 |
| null | 0.4993 | 0.4993 | 0.4993 | 0.4993 | 0.0000 (0.0000) | 0/20 |
| misleading | 1.0000 | 0.5007 | 1.0000 | 0.6511 | 0.4993 (0.0054) | 20/20 |
| scarce | 0.5002 | 0.5002 | 0.5002 | 0.5002 | 0.0000 (0.0000) | 0/20 |
| count2 | 1.0000 | 0.7649 | 1.0000 | 0.7649 | 0.2351 (0.0056) | 20/20 |

Values are means of per-seed final evaluation success. The deployment rule falls
back to the current-observation table when no repair is certified. Differences
compare prediction-selected construction with prediction-selected declared
initial-vector/lag programs. All methods share episodes and fitting procedure.

## Frozen primary analysis
- parity: observed mean difference 0.499683; seed SD 0.005576; descriptive t95 [0.4970729471863741, 0.5022922871886258]; one-sided sign p=9.53674316e-07; frozen gate passed=True.
- xor: observed mean difference 0.501660; seed SD 0.005199; descriptive t95 [0.49922708316086256, 0.5040932293391375]; one-sided sign p=9.53674316e-07; frozen gate passed=True.

The sign tests assess positive paired seed direction (ties omitted), with
Bonferroni .025 per test. The .20 threshold applies to the OBSERVED mean only;
passing does not prove a population mean gain >=.20. Descriptive t95 intervals
assume approximately suitable seed-mean behavior; the finite seed panel is not
a distribution-free population guarantee. Both gates must pass for the primary
conjunction. No other scenario receives confirmatory significance claims.

## What changed, and what failed
The grammar generates persistent-event, parity, bounded-count and XOR memory
programs from public histories; it does not identify an unrestricted state
space. The XOR task requires combining two stream summaries; it is deliberately
within the grammar's expressivity, not an out-of-distribution benchmark.

The noisy task exposes a failure of prediction-based deployment at this
conservative verification budget: examine the separately certified control
column rather than assuming predictive abstention proves memory useless.
The null and scarce conditions test false repairs and valid abstention. Null
waits cannot justify retirement; additional evidence or different thresholds
would need a new declared budget. The misleading proposal feature is explicitly
correlated with the target only during proposal; fresh verification protects
against installing an uncertified shortcut, while not guaranteeing discovery
will always retain a useful candidate in its top five.

Noisy/control differences and count/last/initial/misleading outcomes are secondary.
Atom/XOR shortlist rows are candidate-level descriptions, NOT a composition-removal
ablation. No new PPO, GRU, full-action navigation, RockSample construction,
continuing-trajectory guarantee or online adaptation result is claimed.

## Costs and uncertainty
Seed-level rows, heads, receipts, data hashes, final metrics and confidence
estimates are in results/confirmatory.json. secondary-summary.json contains
per-seed memory register costs, first certificate checkpoints, deployed Brier
losses, and control-minus-prediction comparisons. There are 5 constructed and
17 declared heads per run. All 32,768 verification episodes are physically
sampled even if a certificate uses an earlier prefix; logical certificate count
is not an actually reduced rollout budget. Timing files record measured wall
time under contention with baseline PPO and are not hardware-normalized claims.

## Reproduced evidence (separate from new findings)
All eight inherited tests, the release's 62-file manifest, original tamper tests,
and four deterministic core replays passed. Independent aggregate and numeric
gate recomputation confirms the failed parent and passing correction; see
baseline/independent-audit.json. Full 80-run PPO replay outcome is appended below; a stored-hash check is not represented as policy retraining.

### Full policy retraining: PASS
All 80 sequential correction jobs (four methods x 20 seeds x nominal 1M steps)
completed with process exit 0. Recomputed scientific hash: `91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d`.
This is a new execution of the inherited experiment, not a new scientific finding.

### New independent-stream replay: PASS
All 180 construction trials regenerated exactly; semantic summary, inventory,
protocol and receipt-link checks passed with process exit 0. All 8 inherited and
16 extension unit/integration tests passed, including stale-receipt and rehashed
summary tamper rejection. PDF builds successfully (four pages).
