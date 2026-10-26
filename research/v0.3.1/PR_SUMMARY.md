# Adversarial audit, finite-head bounds and external Tiger validation

v0.3's fast checker could accept an uncertified deployment after rehashing, and
its noisy predictive abstention conflated a conservative range/budget with a
fundamental limitation. This branch preserves all prior files and adds tested
selection reconstruction, finite-value/reuse guards, conditional frozen-head
Brier ranges, and explicit assumption counterexamples.

A locally frozen260-run fresh challenge raises noisy-goal deployment from50.04%
to79.97% with tighter bounds, but records near-chance triple parity/observed-noise
failures and zero success after regime transfer. Forty fresh full-action POBAX
Tiger PPO jobs show that a manually supplied public counter improves on a weak
trained memoryless baseline while remaining unreliable: mean return-6.51 versus
GRU+3.79. No external automatic construction/certification or general competence
claim is made.

The original Zenodo archive/PDF/checksums now verify against all62 inherited
files. Primary-source comparison corrects Hansen's venue to UAI1998 and narrows
novelty to an auditable methodology case study. Includes raw outputs, frozen
protocol/source/runtime bindings, falsification tests, semantic/replay tools,
resource records, manuscript/PDF, metadata and separate release inventory.

Validation scopes and exact final status are in REPRODUCTION_REPORT.md: inherited
24 tests, new18 tests (17pass,1intentional expected failure), original180-trial
exact replay, new260-trial replay, and representative four-architecture Tiger
retraining. Expected failure is not counted as a successful coverage guarantee.

Verdict: CONDITIONAL for an audit/methodology publication; broader construction
or competitive-learning claims are not ready. Independent-context second review
is documented; author/human scientific review remains pending. No merge, final
release or Zenodo publication. Only the requested research branch may be pushed.
