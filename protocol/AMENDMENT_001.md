# Amendment 001 — draft protocol invalidation

The first `evaluation.json` (filesystem SHA-256
`ecb92a47458a33e8ca38e2befef872de8f75b6e9b8412d5a7f2641e7320beb0c`) is
invalidated before primary evaluation.

Reason: RockSample seed 307 was used for a 500,000-step feasibility run after
the draft listed it as sealed, while the draft had not fixed RockSample's PPO
budget. That run therefore belongs to development, not sealed evaluation.

No primary T-Maze evaluation seed (101, 131, 173, 211, 257), verifier seed, or
lifecycle seed had been executed. The primary protocol and success gates are
unchanged. Protocol v2 removes seed 307, adds three untouched RockSample seeds,
and fixes the secondary RockSample budget. This amendment is included in the
release manifest and may not be deleted.
