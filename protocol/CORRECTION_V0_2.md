# Confirmatory correction protocol v0.2

This is a new experiment, not a reinterpretation or rerun of sealed v0.1.

Sealed v0.1 failed: the certified persistent-cue representation achieved a
mean 0.7979 success over five seeds, with three perfect and two chance-level
policies. Post-sealed diagnostics on the two failures found that changing only
the PPO learning rate/GAE setting to the POBAX-documented memoryless regime
made both seeds perfect. Those diagnostics are explicitly post hoc and remain
outside all primary evidence.

The correction hypothesis is therefore:

> Given the same certified state program, a memoryless-policy optimizer setting
> aligned with the public perfect-memory control removes the v0.1 training
> instability on a fresh seed distribution.

Twenty new seeds are frozen in `correction_v0_2.json`. Only four necessary
controls are rerun: current observation, TS persistent cue, oracle public
perfect memory, and GRU. The verifier, candidate program, environment,
architecture, action concatenation, step budget, and evaluation code are
unchanged. The sole TS change is learning rate 0.0025 -> 0.00025 and GAE lambda
0.7 -> 0.5. No seed may be retried or replaced.

Success requires TS mean success >= 0.90, TS-current gap >= 0.35, gaps to GRU
and oracle <= 0.10, and at least 17/20 individual TS seeds >= 0.90.
