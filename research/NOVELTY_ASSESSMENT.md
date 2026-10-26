# Novelty assessment

The defensible contribution is an executable, bounded extension: enumerate a
small compositional state-program grammar, freeze proposal-ranked candidates,
then certify separate predictive and terminal-control gains on regenerated
independent episodes using explicit full-family multiplicity allocation.
It closes an engineering/experimental gap from named hand-written programs to
grammar-generated combinations. It does NOT escape finite declared-family
selection: all 300 grammar programs are enumerable and expressivity is chosen
by the investigator. No novel unrestricted induction algorithm is established.

| Prior line | Relationship and limitation |
|---|---|
| Predictive state representations | Littman, Sutton and Singh, *Predictive Representations of State* (2001): history as predictive state predates this work. Our carriers are explicit registers, not a new PSR theory. |
| Program induction | Ellis et al., *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning* (PLDI 2021): compositional program learning is established. This work uses tiny bounded enumeration, without learned libraries or a claim of search novelty. |
| Finite-state POMDP controllers | Hansen, *Solving POMDPs by Searching in Policy Space* (AAAI 1998): memory controllers and policy-space search predate this work. Our fitted terminal policies are far simpler and not a general controller search method. |
| Abstraction selection | Jiang, Kulesza and Singh, *Abstraction Selection in Model-based Reinforcement Learning* (ICML 2015): statistically governed model/abstraction selection is close prior work. We provide an auditable conditional construction fixture, not priority over the general idea. |
| Approximate abstraction | Abel, Hershkowitz and Littman (ICML 2016): value-sensitive abstraction has existing theory. We derive no general value-loss bound. |
| Modern partially observed RL | POBAX's PPO/GRU bridge is retained; exact replay status is recorded in EXPERIMENT_RESULTS.md; no new recurrent-RL comparison is conducted for constructed programs. Tiny terminal fixtures do not establish general POMDP competence. |
| Sequential inference | Original Hoeffding alpha-spending/union-bound proof extends conditionally on proposal data; this is an elementary corollary under fixed-head/independence assumptions, not a new concentration theorem. |

Existing source links for bibliographic verification:
- https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html
- https://proceedings.mlr.press/v37/jiang15.html
- https://proceedings.mlr.press/v48/abel16.html
- https://arxiv.org/abs/2508.00046
- https://arxiv.org/abs/1808.03204

Remote citation metadata was not independently fetched under current network
policy. Bibliographic verification, exhaustive prior-art search and novelty
priority remain publication blockers. These references identify established
research lines; they are not fabricated experimental comparators. The inherited
PSR citation omits Singh; new discussion includes him without altering the
published bibliography. Authorship and publication metadata need author review.
