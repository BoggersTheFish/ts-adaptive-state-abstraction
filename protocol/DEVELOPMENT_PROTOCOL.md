# Development protocol — not sealed evaluation

This file freezes the architecture before development scores are inspected.
Numeric hyperparameters may be tuned only on the development seeds recorded in
`protocol/development.json`. Evaluation seeds are written once after all
thresholds and kill conditions are fixed.

The primary comparison is POBAX `tmaze_10`. All explicit representations use
the same memoryless POBAX ActorCritic network, hidden width, optimizer, PPO
budget, action space, and observation width. Only the deterministic state
encoder differs. The GRU is a named recurrent baseline and is not included in
the same-head assertion. The perfect-memory environment is an oracle control.

The representation verifier is trained on proposal episodes and evaluated on
fresh regenerated verification episodes. Candidate, score, score bounds,
prefix length, tolerance, and maximum sample size are fixed before verifier
outcomes are consumed. Evaluation rollouts are never reused for selection.

The switching experiment is a separate controlled lifecycle fixture. It tests
repair, retirement, and restoration; it is not counted as another independent
POBAX task.
