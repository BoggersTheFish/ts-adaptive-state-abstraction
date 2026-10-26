# Independent implementation/scientific review

A fresh reviewer inspected the change from baseline 2f961ef to freeze 47eaa18,
requirements, code, tests, protocol and confidence contract without editing or
running experiments. No critical defect or information leakage was found.

Important findings and disposition:
- The sign test targets direction, not a .20 mean margin. Frozen analysis is
  retained; .20 is explicitly an observed-mean criterion. Descriptive t intervals
  do not establish a distribution-free population margin.
- The frozen lightweight trial checker checks outer hash and receipt chain,
  but not cross-links. Added post-run research.verify checks receipt payloads,
  summary semantics, exact run inventory, budgets and external protocol/code
  bindings. Full --replay regenerates all trial fields and compares exact hashes.
  A rehashed stale-receipt test first failed and now passes. Frozen computation
  code and protocol remain unchanged.

Minor findings:
- Freeze binds two extension files, not all imports. Runtime/source provenance
  now records inherited source hashes, base/freeze commits, version stack and
  clean freeze-source diff. Original release manifest is independently checked.
- Atom/XOR shortlist rows are descriptive comparisons, not a composition-removal
  intervention; no composition-ablation claim is made.
- Report control-vs-prediction and declared-control comparisons from saved rows
  descriptively, without new confirmatory claims. Included in result tables.

Residual limit: hashes and local commit order do not provide authenticated
external preregistration, prove independence by themselves, or replace human
scientific review. This is automated independent code review, not peer review.
