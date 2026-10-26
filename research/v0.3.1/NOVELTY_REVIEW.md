# Novelty review from retrieved primary sources

See literature/PRIMARY_SOURCE_AUDIT.md for actual URLs, dates, metadata, retrieved-source
digests, failed requests and Zenodo byte verification. This cycle
replaces the earlier network-blocked status; it does not rewrite historical logs.

No foundational novelty claim survives. Predictive state, finite-memory POMDP
controllers, program synthesis, abstraction selection, value-aware representation
learning and time-uniform confidence sequences all have established literature.
The surviving contribution is a small reproducible methodology case study:
semantic falsification of a verifier, conditional finite-head score-range
refinement, an independent-instance challenge, and actual external control
validation with negative findings retained. The mathematical improvement is an
elementary application of conditional bounded-score concentration, not a new
confidence-sequence theorem. It must be judged by measured cost/calibration gains
and transparent failure boundaries, not by the existence of a grammar.

Verified primary comparisons:
- Littman, Sutton and Singh, Predictive Representations of State (NeurIPS2001).
  Publisher PDF includes Singh even though its page metadata omits him.
- Hansen, Solving POMDPs by Searching in Policy Space: UAI1998 pp211–219, not
  AAAI. Author archive arXiv1301.7380 was deposited2013; that is not publication
  year. Finite controller policy search long predates TSASA.
- Jiang, Kulesza and Singh, Abstraction Selection in Model-based Reinforcement
  Learning, PMLR37:179–188 (2015). Closest established model-selection line.
- Ferns, Panangaden and Precup, Metrics for Finite Markov Decision Processes,
  UAI2004; arXiv2012 deposit is not the original publication date. MDP value
  bounds do not automatically transfer to hidden-state histories.
- Abel, Hershkowitz and Littman, Near Optimal Behavior via Approximate State
  Abstraction, PMLR48:2915–2923 (2016).
- Howard et al., Time-uniform, nonparametric, nonasymptotic confidence sequences,
  Annals of Statistics49(2):1055–1080 (2021), verified DOI10.1214/20-AOS1991.
  This is established sequential inference; it does not validate our score
  construction or independence assumptions automatically.
- Ellis et al., retrieved author archive DreamCoder: Growing generalizable,
  interpretable knowledge with wake-sleep Bayesian program learning (2020
  preprint, arXiv2006.08381). This differs from the PLDI title in earlier prose;
  publisher403 prevents independently validating the proposed conference DOI.
- Gelada et al., DeepMDP: Learning Continuous Latent Space Models for
  Representation Learning, PMLR97:2170–2179 (2019). Control-relevant latent
  representation learning is not introduced by TSASA's separate control probe.
- Tao et al., POBAX, arXiv2508.00046: author metadata gives2025-07-31. Benchmark
  coverage and meaningful information gaps are important; tiny supervised
  terminal fixtures are not a substitute for multi-action partial-observation RL.

The original Zenodo v0.2.0 publication is dated2026-08-15,
DOI10.5281/zenodo.21954123. Downloaded archive/PDF/checksum metadata agree, and all
62 inventory entries match the checkout. Publication identity is now verified;
scientific validity and independent experimental replication are separate.

This is a targeted primary-source comparison, not a systematic exhaustive search
or priority determination. Publication claims should focus on the executable
audit and carefully scoped bounds/limitations, with no universal superiority,
state-discovery or novel program-induction claim.
