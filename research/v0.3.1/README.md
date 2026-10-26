# v0.3.1 adversarial audit candidate

**Verdict: CONDITIONAL** for a narrow audit/methodology report. General state
construction and competitive compact POMDP learning remain unsupported.

Start with [results](EXPERIMENT_RESULTS.md), [publication assessment](PUBLICATION_READINESS.md)
and [manuscript PDF](paper/tsasa-v0.3.1-audit.pdf).

This branch fixes derived-selection checking and adds finite-head score ranges,
260 fresh challenge runs and40 external Tiger PPO runs. It preserves every file
from f1ae00c, including all prior frozen results and manifests. New noisy-goal
prediction reaches79.97% versus50.04% with the old generic bound. Three-parity,
observed corruption and regime-transfer failures remain. Tiger compact-counter
mean return is-6.51, versus GRU+3.79; the counter is manually supplied and is not
an external construction/certification result.

## Evidence and decisions

- [SCIENTIFIC_AUDIT.md](SCIENTIFIC_AUDIT.md): findings classified by mechanism/severity.
- [COUNTEREXAMPLES.md](COUNTEREXAMPLES.md): executable falsifications and assumptions.
- [STATISTICAL_REVIEW.md](STATISTICAL_REVIEW.md): conditioning, allocation and inference.
- [EXTERNAL_VALIDATION.md](EXTERNAL_VALIDATION.md): native Tiger setup and failures.
- [NOVELTY_REVIEW.md](NOVELTY_REVIEW.md): primary-source comparison and corrected citations.
- [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md): raw-derived metrics and uncertainty.
- [REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md): exact commands and check scopes.
- [PUBLICATION_READINESS.md](PUBLICATION_READINESS.md): ten-question assessment.
- [PR_SUMMARY.md](PR_SUMMARY.md): review handoff.
- [FINAL_REVIEW.md](FINAL_REVIEW.md): second independent-context automated assessment.

`protocol.json`/`.sha256` bind frozen sources/configuration and disjoint seeds.
`evidence/challenge/` retains every trial's heads, decisions, data hashes and
receipts; `evidence/tiger/` retains every native evaluation return and training
budget. `literature/` retains verified bibliographic metadata, reference URLs/checksums
and the original Zenodo byte audit; full third-party reference texts stay local. `manifest.json` is the separate final candidate inventory.

## Run

Use the existing isolated checkout; do not create another worktree unless asked.
Install the unchanged original dependency lock and materialize the bundled POBAX
checkout as in root REPRODUCE.md. From repository root:

```bash
export PYTHONPATH="$PWD/src:$PWD/external/pobax:$PWD/research/v0.3.1"
export MPLCONFIGDIR=/tmp/tsasa-matplotlib
export XDG_CACHE_HOME=/tmp/tsasa-cache
.repro-venv/bin/python -m unittest discover -s research/v0.3.1/tests -v
.repro-venv/bin/python -m audit031.verify --manifest
.repro-venv/bin/python -m audit031.verify --part challenge --replay
.repro-venv/bin/python -m audit031.verify --part tiger --replay
```

Tiger replay checks all40 stored runs and exactly retrains the first seed across
all4 methods. It does not retrain all40 a second time. New tests include one
intentional expected failure of an invalid coverage assertion, reported separately.
See REPRODUCTION_REPORT.md for original tests/replay, fresh-output commands and
PDF/figure regeneration. Do not overwrite historical evidence or regenerate old
manifests to hide this additive subtree. No secret, service or GPU is required.

No merge, final release or Zenodo deposit is performed. A research-branch push is
separately authorized by the request if native Git credentials permit it.
