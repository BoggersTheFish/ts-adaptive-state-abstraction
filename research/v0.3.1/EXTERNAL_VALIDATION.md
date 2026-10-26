# External benchmark: full-action Tiger

This is a new external task relative to the inherited Simple Chain, T-Maze and
RockSample suite: POBAX's classic tiger-alt-start model, supplied in pinned
upstream commit a5e1d62d14e4efe783885b9d4f19cffa2a568eec. Model T/R/phi and sensor
law .85 remain unchanged; a declared64-step cap bounds episodes. Upstream README
identifies github.com/taodav/pobax; the native file cites the classic pomdp.org
Tiger example. No new synthetic task is relabelled as external.

## Compatibility and fairness
Two actual upstream errors blocked execution: load_pomdp instantiates the Gym
class with JAX arguments, and JAX step_env marks policy action static. The local
adapter uses native load_spec and JAX POMDP, invoking the unchanged native step
body without its incorrect annotation. Tests first reproduced failures, then
verified traced actions, dimensions, reward and reset semantics. No upstream
file changed; all309 tracked Python/POMDP source hashes and clean Git status
are recorded in evidence/materialized-pobax.json.

Four learned methods have500736 actual steps,16 vector environments, rollout64,
MLP/GRU hidden width32 and common PPO settings. Training rewards are multiplied
by.01 after failed unscaled DEVELOPMENT runs; confirmation uses that frozen
setting for all methods. Positive scaling preserves reward preference but changes
optimization and its interaction with entropy/value terms. Raw-reward evaluation
is separate. Development seeds differ across scaling settings, so the causal scaling effect
was not isolated. No method-specific holdout tuning is performed.

MLPs have5796 parameters and identical8-value padded observations plus3-action
concatenation. The GRU has8900 parameters. The counter adds one public signed
register clipped to[-4,4] (nine states, four logical bits). The oracle has
privileged latent one-hot observations. Neither oracle information nor recurrent
parameter count is falsely described as matched. The counter is hand engineered;
this does not establish external grammar construction or certification.

## Completed experiment
Ten fresh training seeds70001–70010, four methods,40 runs. Every learned policy
is evaluated on2048 freshly reset native first-complete episodes; terminal reward
is included and later autoreset episodes masked. Metric: undiscounted capped
64-step episodic return. Training/native discount.95 is not this metric.

| Method | Mean native return | Seed SD | Descriptive seed t95 |
|---|---:|---:|---|
| counter | -6.508545 | 16.354127 | [-18.207582322063775, 5.190492478313775] |
| gru | 3.791992 | 0.279117 | [3.59232406129684, 3.99166031370316] |
| memoryless | -29.633350 | 22.669352 | [-45.85002718421801, -13.416672034531995] |
| oracle | 6.177490 | 12.087837 | [-2.4696276117996803, 14.82460808054968] |

Counter-minus-memoryless paired mean=23.124805;
one-sided sign p=0.0009765625; frozen
direction gate passed=True. This does NOT prove a population
mean margin of2 or competitiveness with strong recurrent/known-model policies.
Counter-minus-GRU descriptive mean=-10.300537.

Known-model diagnostics on2048 episodes: one-listen reactive=-7.7578125,
fixed±3 evidence threshold=5.20703125, latent oracle=10. The threshold reference
uses the known sensor law but is not proven Bayes-optimal for the finite horizon.
The analytic reactive expectation is-7.5. These are model-knowledge diagnostics,
not equal-budget trained competitors. The learned memoryless mean is much worse,
so beating it cannot establish a strong control contribution.

## Negative findings
Compact public evidence memory does not ensure reliable PPO learning: three
counter seeds have negative returns, whereas the GRU is consistently positive
and much less variable. Even the learned latent oracle has one failure. No seed
was replaced. This implicates budget/optimizer robustness as well as the limits
of the representation claim; it does not show that the counter lacks sufficient
information. A stronger external test needs independently tuned controls and
fresh seeds, not tuning this holdout until TSASA looks good.

## Reproducibility
All40 raw return arrays, seed means, parameter counts, budgets and scientific
hashes are retained in evidence/tiger/. The first seed across all four methods
was retrained and matched its scientific hashes exactly; this is representative
exact replay, not a claim that all40 jobs were retrained twice. No complementary
binary counterfactual scores were used on Tiger. No formal external policy-value
certificate is claimed; uncertainty is empirical across training seeds.
