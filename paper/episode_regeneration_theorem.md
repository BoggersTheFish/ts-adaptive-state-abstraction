# Episode-regeneration confidence contract

Let episodes be indexed by `i` and let `F_(i-1)` denote everything observed
before episode `i`. The verifier may choose its next declared candidate and
probe predictably from `F_(i-1)`. Once chosen, the candidate, probe, score, and
score bounds are frozen before episode `i` is observed.

For candidate `h`, probe `c`, and episode `i`, let the paired candidate-minus-
baseline score be `Z_i(h,c) in [a,b]`. Within an episode the trajectory can be
arbitrarily dependent. Across reset episodes we require the conditional score
contract used by Hoeffding's lemma; in the experiments, independent simulator
resets give this regeneration point. Define

`mu_i(h,c) = E[Z_i(h,c) | F_(i-1)]`.

For a prefix code length `L(h)`, candidate-specific declared probe count `C_h`,
global error budget `delta`, and episode count `n`, allocate

`alpha(h,c,n) = delta 2^(-L(h)) / (C_h n(n+1))`.

The implemented radius is

`r(n,h,c) = (b-a) sqrt(log(2/alpha(h,c,n))/(2n))`.

## Theorem

If the declared code lengths obey Kraft's inequality, then with probability at
least `1-delta`, simultaneously for every declared candidate, probe, episode
count, predictable sampling choice, and stopping time,

`| mean_i<=n Z_i(h,c) - mean_i<=n mu_i(h,c) | <= r(n,h,c)`.

Consequently, `LCB > tau_repair` authorises a repair whose average conditional
episode gain exceeds `tau_repair`; `UCB <= tau_retain` rules out a material gain
above `tau_retain`; every other outcome is `wait`.

## Proof

For fixed `(h,c,n)`, conditional Hoeffding gives the stated two-sided bound at
failure probability `alpha(h,c,n)`. Union over all `n` uses
`sum_n 1/(n(n+1)) = 1`. Union over the `C_h` probes cancels `1/C_h`. Union over
candidates costs at most `sum_h 2^(-L(h)) <= 1`. The total failure probability
is therefore at most `delta`. Because the event is simultaneous over all
episode counts, it remains valid under predictable probe selection and optional
stopping. The three-way gate is a direct consequence of this event.

## Exact boundary

This theorem certifies average conditional episode-level gain. It does not
assert that a latent cell has a stationary transition law, identify a hidden
POMDP state, or permit a candidate to be fitted on its own verification scores.
It does not solve arbitrary continuing trajectories without regeneration. The
separate TS dependent-trajectory v0.1 result covers observed controlled-Markov
coordinates, not general hidden-state POMDP aggregates.
