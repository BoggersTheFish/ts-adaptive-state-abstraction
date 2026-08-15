# Novelty boundary against adjacent work

| Line of work | What it already establishes | What this artifact adds | Remaining gap |
|---|---|---|---|
| Predictive state representations | Histories can be represented by action-conditional predictions of future observations. | No claim to invent predictive state; adds a verifier-authorised lifecycle over a finite declared program family. | Candidate programs remain scaffolded and finite. |
| Causal states / computational mechanics | Minimal predictive equivalence classes under a process law. | Operational split/retain/wait decisions with finite, held-out, anytime-valid evidence and receipts. | No general causal-state reconstruction theorem here. |
| Bisimulation and approximate state abstraction | Reward/transition-preserving state aggregation and value-loss bounds. | Episode-boundary certification under partial observation plus retirement/restoration. | No new global value-loss bound; RockSample remains approximate and secondary. |
| Abstraction selection | Statistical/model-selection criteria can choose among abstractions with finite-sample guarantees. | Prefix-priced structural proposals, explicit abstention, changing-regime retirement, receipt-backed restoration, and an executable audit trail. | This is the closest prior line; the novelty is a combination and lifecycle, not a wholly disjoint problem. |
| Self-predictive RL | State and history representations share self-predictive structure; learned objectives can produce useful features. | Structural changes do not receive authority from an optimizer alone; a separate held-out verifier gates them. | The current verifier is not trained jointly with PPO. |
| Recurrent / finite-memory POMDP agents | GRUs, frame stacks, belief filters, and PSR-like recurrent filters can solve memory tasks. | A compact interpretable carrier selected before policy training, with evidence for why it was installed and later retired/restored. | No claim of universal superiority to recurrent agents. |
| POBAX | Standard memory-improvable tasks, JAX implementations, recommended PPO/GRU baselines. | Uses pinned POBAX Simple Chain, full-action T-Maze, and RockSample 5x5 as an external benchmark bridge. | Only T-Maze receives a confirmatory 20-seed result. |

## One-sentence defensible contribution

This work demonstrates that a finite, prefix-priced history-program family can
be governed by held-out episode-level anytime evidence, and that the selected
one-bit T-Maze carrier supports oracle-level control with a memoryless policy on
a preregistered 20-seed confirmation, while preserving the failed parent run
that exposed optimizer instability.

## Primary sources

- Littman and Sutton, *Predictive Representations of State*, NeurIPS 2001:
  https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html
- Ferns, Panangaden, and Precup, *Metrics for Finite Markov Decision
  Processes*: https://arxiv.org/abs/1207.4114
- Jiang, Kulesza, and Singh, *Abstraction Selection in Model-based
  Reinforcement Learning*, ICML 2015:
  https://proceedings.mlr.press/v37/jiang15.html
- Abel, Hershkowitz, and Littman, *Near Optimal Behavior via Approximate State
  Abstraction*, ICML 2016: https://proceedings.mlr.press/v48/abel16.html
- Hefny et al., *Recurrent Predictive State Policy Networks*, ICML 2018:
  https://proceedings.mlr.press/v80/hefny18a.html
- Ni et al., *Bridging State and History Representations: Understanding
  Self-Predictive RL*: https://arxiv.org/abs/2401.08898
- Howard et al., *Time-uniform Chernoff bounds via nonnegative
  supermartingales*: https://arxiv.org/abs/1808.03204
- Tao et al., *Benchmarking Partial Observability in Reinforcement Learning
  with a Suite of Memory-Improvable Domains*: https://arxiv.org/abs/2508.00046
