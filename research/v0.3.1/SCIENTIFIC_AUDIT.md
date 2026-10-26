# Hostile scientific audit

Starting point f1ae00c. Read source, frozen protocols, records, manuscript and
statistical implementation rather than treating previous reports as authority.
Independent reviewers inspected v0.3 and new frozen algorithms without seeing
new confirmation outcomes. Original artifacts are never rewritten.

| Classification | Finding / mechanism | Severity and consequence | Correction / evidence |
|---|---|---|---|
| Confirmed defect | Fast v0.3 semantic verifier checks rows/receipt links but not derived deployment selections. An uncertified null row copied into selection with a fabricated success survives rehashing and summary recomputation. | Important: fast-check approval is not semantic proof of deployment validity. Original full replay catches it; original records pass corrected inspection. | bounds.selection_failures derives certified membership, price/register/name tie-break and aliases. Rehashed-selection unit test and evidence/counterexamples.json. New trial checker derives its own selections. |
| Confirmed defect | Inherited estimate_gain does not reject NaN explicitly. Comparisons with NaN do not establish declared boundedness. | Important input-contract weakness; finite original experiments are unaffected. | New gate rejects all nonfinite scores/bounds and out-of-bound observations before confidence calculation. |
| Confirmed upstream incompatibility | POBAX classic factory selects Gym rather than JAX class; native step_env marks action static. | Prevents traced full-action Tiger training, not a scientific failure of TSASA. | Tested local adapter uses pinned load_spec, native JAX POMDP and unchanged step_env body without the erroneous annotation. Upstream checkout stays clean. Red/green logs retained. |
| Confirmed bibliography defect | Hansen policy-space paper cited as AAAI; primary author source says UAI1998. | Material citation accuracy, not algorithmic novelty. | New manuscript cites verified UAI venue. Inherited text remains preserved. |
| Potential weakness | Candidate labels were generated with searched grammar primitives. | No latent input leakage found, but 100% on planted expressive tasks is expected and does not establish broad discovery. | New generator uses independent procedural labels; independent streaming interpreter tested against all300 programs; held-out long horizons and parity degree3. |
| Potential weakness | Noisy predictive abstention depends on generic [-1,1] range and sample budget. | It is not an inherent failure of predictive state. Expected gain .09 minus old radius .04785693 is below .05 threshold. | Exact frozen-head Brier range enumeration; conditional proof and fresh paired experiment. No verification data enter bounds. |
| Potential weakness | Freeze bound only two extension source files. | Imported scientific code could change without original runner refusing it. | New protocol binds all TSASA source, relevant v0.3 code, new computational modules, dependency lock, runtime versions and bundled upstream; materialized upstream tree independently checked. |
| Potential weakness | Binary complementary reward law reveals supervised goal labels. | Control certificates are mathematically valid only under this task-specific coupling; no general off-policy theorem. | New Tiger benchmark uses actual full-action trajectories and native returns, never complementary-action reconstruction. |
| Potential weakness | Snapshot/lag baseline cannot represent general parity. | Procedurally equal data is not equivalent competitive expressivity. | External GRU, hand-engineered public counter, memoryless and latent oracle share PPO settings; strong known-model reactive/evidence-threshold diagnostics added. |
| Unsupported concern | Unaccounted300-way multiplicity or direct evaluation-to-discovery leakage in original sampler. | Not supported by inspected implementation. | Kraft mass5317/32768; two declared probes, independent three streams and across-run delta allocation are sufficient under frozen-head contract. |
| Unsupported concern | Claimed80.12% is a formal performance lower bound. | Original data do not support that interpretation. | It is mean empirical final success .8011779785, seed SD .00417448; descriptive t95 [.79922426,.80313170]. Planted20% goal flips give .8 Bayes ceiling. |

## Assumption falsification
One fair Rademacher observation copied32768 times yields a false repair with
probability1/2 if treated as independent episodes. This violates the contract,
not the stated independent sampler. The negative-control test is expected to
fail the unsafe coverage assertion; a separate passing guard test rejects known
duplicate episode IDs. Unique caller-provided IDs do not prove independence.

A within-verification regime switch gives valid historical prefix evidence but
can destroy future performance. This condition is excluded from stationary-law
performance claims. Concentration around average conditional means over a fixed
prefix can still hold for independent nonidentically distributed episodes; that
fact does not certify a future regime. See STATISTICAL_REVIEW.md.

## Independent acceptance boundary
No critical allocation error or observation leak was found under the stated
finite-family contract. This is not acceptance of foundational novelty, an
externally authenticated preregistration, or general POMDP competence. Full
replay and external validation outcomes are recorded separately from this audit.
