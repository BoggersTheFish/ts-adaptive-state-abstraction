# Frozen claim and scope

## Primary claim

On declared partially observable tasks with independent episode resets, a
finite candidate program family, and bounded episode-level diagnostics, an
agent can certify when its current history abstraction is inadequate, install
the cheapest certified repair, abstain when evidence is inconclusive, retire a
repair after a certified regime change, and restore a previously verified
repair from a hash-bound receipt.

## Empirical claim to test

On POBAX T-Maze, a memoryless PPO policy supplied with a verifier-selected
finite state program should substantially outperform the current-observation
policy, approach the recurrent and public perfect-memory controls, and expose
an auditable reason for every structural revision. The policy architecture and
training budget are held fixed across explicit state programs.

## What is not claimed

- No unrestricted state, language, or program discovery.
- No guarantee for arbitrary within-episode adaptive tests; the theorem's
  unit is one independently regenerated episode.
- No assumption that the POMDP's hidden state is finite merely because a
  finite observer-facing abstraction is useful.
- No claim that TS introduced predictive state representations,
  self-predictive abstraction, bisimulation, belief filtering, recurrent RL,
  PPO, or POBAX.
- No claim of superiority to every recurrent agent or every POMDP method.
- RockSample is a bounded feasibility stress test, not evidence of general
  belief-state discovery.

## Novelty boundary

The contribution under test is the representation lifecycle, not prediction
alone: prefix-priced proposals; anytime-valid held-out certification; explicit
wait/abstain; minimum-price authorised repair; retirement and receipt-backed
restoration under changing constraints; and fail-closed provenance.

## Standard vocabulary

| TS vocabulary | Standard AI vocabulary |
|---|---|
| predictive quotient | state/history abstraction |
| dynamic closure | Markov or self-predictive representation |
| obstruction | certified abstraction violation |
| repair | state split, merge, or memory construction |
| receipt | auditable evidence and decision record |
