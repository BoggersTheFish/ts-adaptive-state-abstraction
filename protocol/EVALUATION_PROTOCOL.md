# Sealed evaluation protocol

Frozen on 14 August 2026 after inspecting only development seeds 11, 23, and
47. The five evaluation seeds in `evaluation.json` were not run before this
file was written. Any change to candidate programs, verifier score, confidence
budget, PPO architecture, optimizer setting, training horizon, success gates,
or seed list invalidates the sealed label.

## Primary sequence

1. Run the named POBAX Simple Chain diagnostic.
2. Run the T-Maze proposal/verification gate on fresh regenerated episodes.
3. Require selection of `persistent-initial-cue` without latent-state access.
4. Train the six frozen policy methods on all five sealed seeds.
5. Run the standard -> null -> standard-return lifecycle.
6. Run the RockSample feasibility stress test. Its outcome is secondary and
   cannot rescue or invalidate the primary T-Maze claim.
7. Build the receipt chain, hash all evidence, and run tamper tests.

## Primary success gates

- TS mean T-Maze success is at least 0.90.
- TS exceeds current-observation PPO by at least 0.35 success probability.
- TS is within 0.10 success probability of both the GRU and oracle controls.
- At least four of five TS seeds individually achieve 0.90 success.
- The verifier authorises `persistent-initial-cue` and never receives POBAX
  `TMazeState.grid_idx` or `TMazeState.goal_dir`.
- The null epoch certifies retirement and the returning epoch certifies the
  exact prior program before receipt-backed restoration.
- The final evidence and receipt chain verify, and a one-byte evidence mutation
  is rejected.

The fixed-lag and frame-stack results are secondary comparisons. No gate
requires TS to beat the GRU, and no RockSample result is promoted to a primary
claim.

## Fixed policy settings

Every method receives 1,000,000 environment steps. Explicit programs use the
same POBAX memoryless ActorCritic class with hidden width 32. Current
observation, fixed lag, TS, and oracle have 5,861 parameters. The 12-frame
stack has a larger input and 7,269 parameters. The GRU is a named architectural
baseline with 8,837 parameters.

All methods use 32 vector environments, rollout length 64, four minibatches,
four PPO update epochs, entropy coefficient 0.01, value coefficient 0.5, and
linearly annealed learning rate. Method-specific learning rate and GAE lambda
were frozen from POBAX recommendations plus development-only tuning and are
serialized in every run receipt.
