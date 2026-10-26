# Fresh experiment results

Protocol SHA-256 `3aab0c15bdd2d8466459fa38d5be2a3a441cd71b6f6236f646a002f68fee3c77`, frozen in8041cc3
before confirmatory execution. All260 fresh-instance runs and40 full-action
Tiger PPO runs completed once. All primary/secondary distinctions are preserved.

## Fresh instance challenge

| Scenario | Old prediction | Sharp prediction | Control | Sharp repairs |
|---|---:|---:|---:|---:|
| parity | 1.0000 | 1.0000 | 1.0000 | 20/20 |
| last | 1.0000 | 1.0000 | 1.0000 | 20/20 |
| xor | 1.0000 | 1.0000 | 1.0000 | 20/20 |
| triple | 0.5032 | 0.5032 | 0.5032 | 0/20 |
| noisy20 | 0.5004 | 0.7997 | 0.7997 | 20/20 |
| noisy35 | 0.4992 | 0.4992 | 0.6491 | 0/20 |
| observed_noise | 0.4995 | 0.4995 | 0.4995 | 0/20 |
| regime | 0.5029 | 0.5029 | 0.5029 | 0/20 |
| within_switch | 0.0000 | 0.0000 | 0.0000 | 20/20 |
| null | 0.5008 | 0.5008 | 0.5008 | 0/20 |
| scarce | 0.5012 | 0.5012 | 0.5012 | 0/20 |
| shortlist1 | 1.0000 | 1.0000 | 1.0000 | 20/20 |
| shortlist20 | 1.0000 | 1.0000 | 1.0000 | 20/20 |

Values are per-seed mean final success. A rejected/uncertain repair falls back to
the frozen current-observation policy. Cases use20 fresh seeds and held-out
horizons31/53/89, randomized signal-feature permutations and denser distractors.
Each standard run has2048 proposal,32768 verification and4096 evaluation episodes;
scarce verification64. Three-parity, observed corruption and regime-switch cases
are deliberate limits, not new successes. Labels use an independent procedural
generator, not searched Program/encode calls. The independent streaming
interpreter matches all300 program semantics in tests; this is component-level
independent implementation validation, not an independent full-system replication.

Primary noisy20 sharp-minus-old observed improvement=0.299255,
seed SD=0.007998, descriptive t95=[0.29551229700236, 0.30299844518514],
one-sided sign p=9.53674316e-07; frozen gate passed=True.
The test establishes direction with a descriptive observed-effect threshold,
not a population mean improvement>=.20. At35% goal noise, ideal Brier gain is
.25-(.35*.65)=.0225, below the fixed .05 repair target even with unlimited data,
while ideal control gain is.15. This is a score/threshold distinction, not proof
that memory is useless. Observation corruption is a separate information loss;
smaller ranges cannot manufacture missing public signal.

within_switch is excluded from stationary-law future-performance claims. An
early valid prefix certificate can install a policy whose post-switch success
is zero. It is a counterexample to transfer claims, not to historical bounded
conditional-mean concentration. Triple parity lies outside the two-operand
family, so merely raising certification confidence cannot solve it.

## External Tiger validation

| Method | Mean native return | Seed SD | Descriptive t95 | Parameters |
|---|---:|---:|---|---:|
| memoryless | -29.633 | 22.669 | [-45.850, -13.417] | 5796 |
| counter | -6.509 | 16.354 | [-18.208, 5.190] | 5796 |
| gru | 3.792 | 0.279 | [3.592, 3.992] | 8900 |
| oracle | 6.177 | 12.088 | [-2.470, 14.825] | 5796 |

Metric: undiscounted first complete capped64-step episodic return, not success
probability or a formal lower bound. Each method/seed received500736 actual
training steps,16 environments, rollout64 and32 hidden units, shared PPO settings
and positive .01 reward scale during training only. Evaluation uses2048 fresh
native episodes with raw rewards. MLPs share padded input and parameter count;
GRU has more parameters; oracle has privileged latent observations. The public
counter is hand engineered, not discovered by the300-program terminal grammar.

Primary counter-minus-memoryless observed return difference=23.124805,
seed SD=17.155828, descriptive t95=[10.852264859568418, 35.397344515431584],
one-sided sign p=0.0009765625; frozen gate passed=True.
Counter-minus-GRU descriptive comparison: {'n': 10, 'mean': -10.300537109375, 'seed_sd': 16.299796272456316, 'descriptive_t95': [-21.960708938791523, 1.359634720041523], 'positive': 4, 'nonzero': 10, 'one_sided_sign_p': 0.828125}.
Both primary tests use Bonferroni .025; secondary outcomes are not promoted.

Known-model diagnostic returns: [('reactive', -7.7578125), ('bayes', 5.20703125), ('oracle', 10.0)].
Reactive uses one listen then the opposite door; its theoretical expected return
is-7.5. The diagnostic named bayes is a fixed ±3 evidence-threshold policy, not
a verified optimal finite-horizon solver. These controllers use model knowledge,
not an equal training budget, and serve as diagnostic reference points.

## What failed and why
Tighter ranges address unnecessary conservatism for frozen predictive heads, not
grammar expressivity, observation information loss or regime transfer. Compact
memory does not guarantee reliable PPO optimization. Seed-level distributions
and known-model controls expose learning failures rather than selecting a good
seed. Further optimizer/step-budget analysis would need new development and
fresh confirmation; no tuning is performed on this final holdout.

## Uncertainty and sample efficiency
All raw trials/returns, frozen heads, configurations, hashes and receipts are
retained. analysis.json lists per-seed certificate prefixes, logical register
costs, retain/wait counts and paired effects. Physical verification always uses
the full declared budget; smaller certificate prefixes are logical sample costs,
not measured simulator-step savings. Times are recorded under CPU contention.
Zero false repairs in20 null seeds alone would have a two-sided95% binomial
upper bound of0.1684; it does not empirically verify a
.01 global error guarantee. That guarantee depends on the stated mathematical
contract, which the dependent-episode counterexample deliberately violates.
