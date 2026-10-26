# Executable counterexamples and negative controls

Run from repository root with PYTHONPATH=src:external/pobax:research/v0.3.1:
`python -m audit031.falsify` and
`python -m unittest discover -s research/v0.3.1/tests -v`.

1. **Rehashed uncertified deployment (confirmed verifier defect).** Copy an
   original null row with prediction decision wait into constructed_prediction
   and prediction_selected, set its evaluation_success=1, recompute trial,
   summary and experiment hashes. Original fast verify_experiment returns no
   failures; new selection_failures reports selection. Original evidence stays
   on disk unchanged. Full original replay rejects the alteration.
2. **Dependent pseudo-episodes (critical assumption violation).** Draw one
   X∈{-1,+1} fairly and repeat it32768 times. The marginal mean is0. On X=+1,
   original gate repairs with LCB>.95, so false certification probability=.5,
   not δ=.01. This does not refute the correct conditional Hoeffding statement;
   its regeneration assumption has been removed. The expected-failure test
   deliberately asserts the false extension and fails. Passing guard test
   rejects known repeated IDs. Concealed dependence still cannot be detected
   from IDs alone.
3. **Three-feature parity (expressivity challenge).** XOR of three independent
   stream parities lies outside the grammar's unary and two-operand XOR family.
   Independent generator and held-out seeds quantify failure rather than adding
   the missing answer after observing confirmation.
4. **Post-certificate regime switch (future-transfer counterexample).** Proposal
   and first75% of verification follow one relation; final verification suffix
   and evaluation invert it. Early evidence can legitimately certify the old
   model's prefix advantage while final policy success collapses. No automatic
   future-stability or restoration claim follows from the old receipt.
5. **Unobserved label vs observation corruption.** Goal noise .2 still allows
   useful parity prediction; observed symbol flips compound across long parity
   histories and can erase predictability. New trials distinguish these noises.
6. **Nonfinite scores.** NaN evades the inherited ordinary bound comparisons.
   New gate raises ValueError before calculating any certificate.

All material reproductions are synthetic counterexamples or fresh experiments,
not edits to original artifacts. A planted expressivity limit or changed regime
is a methodological boundary, not evidence of malicious leakage or a false
mathematical theorem under its assumptions.

Repeated-X nuance: under the original average-conditional-mean target, μ_1=0
and μ_i=X after the first observation. Its average is therefore almostX, and
there is no contradiction of that martingale statement. The counterexample
refutes an unsafe marginal/stationary-null interpretation after removing
regeneration, not the original correctly stated conditional-mean theorem.
