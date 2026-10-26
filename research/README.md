# TSASA v0.3 research candidate

Start with [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md),
[BASELINE_AUDIT.md](BASELINE_AUDIT.md), and
[the manuscript](paper/tsasa-v0.3-research.pdf).
This directory extends v0.2 without changing any inherited release file.
The root README remains the historical v0.2 README; this is the research-cycle
README. Publication is not authorized or performed.

## Reproduce

From `/workspace/ts-adaptive-state-abstraction` (or the root of an extracted
checkout), use the existing isolated checkout. Do not create another Git worktree
unless explicitly requested. Linux CPU, Python 3.12, roughly 5 GB installed
packages, 32 GB RAM available in this run, four effective CPU cores.

```bash
python3.12 -m venv .repro-venv
.repro-venv/bin/python -m pip install -r requirements-pobax-lock.txt
# Only when external/pobax does not already exist:
git clone ./external/pobax-a5e1d62.bundle ./external/pobax
export PYTHONPATH="$PWD/src:$PWD/external/pobax"
export MPLCONFIGDIR=/tmp/tsasa-matplotlib
export XDG_CACHE_HOME=/tmp/tsasa-cache
```

No API keys, services or GPU are needed. Keep inherited HTTPS proxy/CA settings
and verification enabled. The bundled upstream checkout must resolve to
`a5e1d62d14e4efe783885b9d4f19cffa2a568eec`. Pinned packages, including JAX 0.11.0,
are required for the historical replay. New construction uses NumPy 2.5.2 and
SciPy 1.18.0; Python in this machine was 3.12.14.

```bash
.repro-venv/bin/python scripts/release_manifest.py --verify
.repro-venv/bin/python -m unittest discover -s tests -v
.repro-venv/bin/python -m unittest discover -s research/tests -v
.repro-venv/bin/python scripts/tamper_test.py
.repro-venv/bin/python -m research.audit_baseline
.repro-venv/bin/python scripts/reproduce.py
.repro-venv/bin/python scripts/reproduce.py --full-correction
.repro-venv/bin/python -m research.verify --manifest
.repro-venv/bin/python -m research.verify
.repro-venv/bin/python -m research.verify --replay
```

Full correction replay runs 80 sequential PPO jobs at a nominal 1M steps each.
It never overwrites original artifacts. **Do not run** scripts/run_sealed.py or
scripts/run_correction.py for reproduction: those scripts write canonical files.
The construction replay regenerates all 180 trial hashes exactly and recomputes
summaries, protocol bindings, inventory and receipt cross-links. Local hashes
prove consistency relative to expected digests, not authorship or publication.

For a fresh construction output, use a NEW path outside the release inventory:

```bash
.repro-venv/bin/python -m research.run \
  --protocol research/confirmatory.json --output /tmp/tsasa-construction-replay.json
.repro-venv/bin/python -m research.verify --artifact /tmp/tsasa-construction-replay.json
```

The runner refuses to overwrite evidence and validates the protocol digest and
two frozen implementation files before confirmation. It writes timings beside
the result; scientific hashes exclude those separate timing files. Preserve
both. For a smaller exploratory budget, copy research/development.json to a new
path, edit budgets/seeds and use `--development`; do not call that output sealed
or alter the frozen confirmatory protocol.

Generate the table, descriptive secondary comparisons and figure from saved data:

```bash
.repro-venv/bin/python -m research.report
mkdir -p /tmp/tsasa-paper-build
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory /tmp/tsasa-paper-build research/paper/main.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory /tmp/tsasa-paper-build research/paper/main.tex
```

Rendered PDF is retained in paper/. Rebuilding plots/PDF can change timestamps
or binary rendering; verify experiment scientific hashes rather than claiming
bit-identical PDF builds. The manifest binds the retained release files. Only
maintainers preparing a new reviewed candidate should regenerate it with
`python -m research.verify --write-manifest`.

## Evidence map

- confirmatory.json / confirmatory.sha256: locally frozen protocol and digest.
- results/confirmatory.json: all seed-level heads, scores, decisions and receipts.
- results/secondary-summary.json: memory registers, logical certificate sample
  counts, Brier loss and descriptive control/prediction differences.
- baseline/: raw test, integrity, deterministic and full PPO replay logs,
  independent semantic baseline audit and runtime/source provenance.
- CONFIDENCE_CONTRACT.md: conditional construction assumptions and limitations.
- REVIEW.md: independent code review and dispositions.
- manifest.json: separate research inventory; inherited release/manifest.json
  remains unchanged and continues to verify all original 62 files.
- zenodo-metadata.json: proposed metadata only, requiring author review.

Novelty and broader scientific claims remain limited; see
NOVELTY_ASSESSMENT.md and RELEASE_READINESS.md. The original Zenodo record could
not be independently retrieved under the current network policy.
