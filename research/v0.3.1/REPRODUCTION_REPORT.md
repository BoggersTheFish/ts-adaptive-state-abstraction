# Reproduction and evidence report

## Distinct meanings
- Exact replay: regenerate the same deterministic scientific output under the
  same source/runtime/configuration/seed.
- Fresh statistical replication/challenge: new seeds and independently generated
  instances test a frozen question, not byte identity with a previous result.
- Independent implementation validation: separate streaming interpreter and
  procedural target implementation cross-check a component. No independent
  implementation of the whole TSASA/RL pipeline is claimed.

## Verified inherited evidence
All62 v0.2 inventory entries match both original Zenodo archive and checkout;
publication metadata/checksums were retrieved directly. All53 v0.3 inventory
entries plus both original manifest root digests remain intact. The original
fast checker defect does not indicate corrupted original selections: corrected
selection derivation accepts them all.

This cycle ran8 inherited tests and16 v0.3 tests, all passing. All180 v0.3 trials
were exactly regenerated; evidence/v03-exact-replay.log reports success. Stored
v0.2 scientific hash91268e5b...e2c27d and the prior80-job replay log were inspected;
that expensive retraining was NOT repeated in this cycle. Original v0.1 failure
and v0.2 correction remain unchanged.

## New execution
- Freeze8041cc3 and protocol digest3aab0c15...fee3c77 precede all confirmation.
-260 fresh challenge runs:20 seeds x13 conditions. Physically9,463,040 generated
  proposal/verification/evaluation episodes, shared between old/sharp comparisons.
-40 fresh Tiger PPO runs:10 seeds x4 methods,500736 actual steps each,
  20,029,440 confirmatory training steps. Evaluation2048 raw first-complete
  native episodes per method/seed.
-Representative exact Tiger retraining: first seed70001, all4 methods; scientific
  hashes match. This is4, not40, repeated training jobs.
-New tests currently18 executed:17 pass and1 deliberate expected failure of an
  invalid independence/coverage assertion. Expected failure is not counted as a
  passing scientific guarantee. No unexpected failing tests remain.
-Full260-trial challenge replay completed with exit0, verified=true and no
  failures; see evidence/challenge-replay.log. All recorded trial hashes matched.
  This is actual regeneration, not merely a stored-hash check.

## Runtime, source and resources
Python3.12.14; NumPy2.5.2; SciPy1.18.0; JAX/JAXLIB0.11.0; original complete
requirements-pobax-lock.txt. Full installed package names/versions are retained.
Four effective CPU cores,32GiB limit. In-flight RSS/high-water snapshots and
thread counts are in evidence/resources.json; they are not final per-job peaks.
Per-run wall times and exact budgets are retained; concurrent execution means
these are not hardware-normalized speed benchmarks.

The new protocol binds all TSASA scientific source, relevant original research
source, frozen computational modules, dependency lock, runtime versions and
bundled POBAX bytes. The materialized upstream checkout is independently clean
at a5e1d62d14e4efe783885b9d4f19cffa2a568eec, with309 source hashes retained.
Report/semantic-auditor modules added after freeze do not change experimental
computation; their bytes are covered by the final candidate inventory.

## Exact commands
From repository root, use the existing isolated checkout; do not create another
Git worktree unless requested. With pinned .repro-venv and bundled upstream:

```bash
export PYTHONPATH="$PWD/src:$PWD/external/pobax:$PWD/research/v0.3.1"
export MPLCONFIGDIR=/tmp/tsasa-matplotlib
export XDG_CACHE_HOME=/tmp/tsasa-cache
.repro-venv/bin/python -m unittest discover -s tests -v
.repro-venv/bin/python -m unittest discover -s research/tests -v
.repro-venv/bin/python -m unittest discover -s research/v0.3.1/tests -v
.repro-venv/bin/python -m research.verify --replay
.repro-venv/bin/python -m audit031.falsify
.repro-venv/bin/python -m audit031.verify
.repro-venv/bin/python -m audit031.verify --part challenge --replay
.repro-venv/bin/python -m audit031.verify --part tiger --replay
.repro-venv/bin/python -m audit031.verify --manifest
```

Old research.verify --manifest dynamically inventories every file under research/
and therefore sees this additive subtree as extra files. Do not rewrite its
frozen manifest to make that historical command pass. New inherited-file checks
verify its trusted original53 entries and manifest digest while allowing only
new v0.3.1 material in the separate candidate inventory.

Fresh outputs must use NEW directories (runner refuses existing paths):

```bash
.repro-venv/bin/python -m audit031.run --protocol research/v0.3.1/protocol.json \
  --part challenge --output /tmp/tsasa031-new-challenge
.repro-venv/bin/python -m audit031.run --protocol research/v0.3.1/protocol.json \
  --part tiger --output /tmp/tsasa031-new-tiger
.repro-venv/bin/python -m audit031.report
mkdir -p /tmp/tsasa031-paper
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory /tmp/tsasa031-paper research/v0.3.1/paper/main.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory /tmp/tsasa031-paper research/v0.3.1/paper/main.tex
```

For fresh extraction first install the original locked dependencies and clone
external/pobax-a5e1d62.bundle into external/pobax as instructed in REPRODUCE.md.
No credentials/services/GPU are needed. Preserve inherited proxy/CA trust and
TLS/package verification. Do not run original run_sealed/run_correction scripts,
which overwrite canonical historical outputs.

Raw per-trial outputs precede summaries; digests and receipts detect changes
relative to expected evidence. They do not authenticate authorship or external
preregistration. Rebuilding plots/PDF may change rendering metadata, so scientific
hashes are distinct from retained binary-artifact checksums.

Final suite accounting:42 tests executed across the8+16+18 suites;41 passed and
1 intentionally failed the unsafe scientific assertion as an expected failure.
There are no unexpected failures. See evidence/validation-final.json.

Native raw-file and experiment-index digests bind measured wall time, so they
need not match between fresh executions. The per-run scientific_sha256 excludes
wall time and is what native retraining compares. Challenge trial hashes exclude
its separately recorded timing file. Scientific replay and binary packaging
integrity are deliberately distinct checks.

Distribution note: the pre-experiment8041cc3 commit is preserved locally as
research/tsasa-v0.3.1-local-freeze. Full third-party reference texts downloaded
for analysis are retained outside the distributable checkout; the public
candidate history is consolidated from f1ae00c with bibliographic facts, URLs,
checksums and all project evidence. This avoids redistributing reference texts.
It does not alter frozen computational files, protocol digests, results or the
actual local freeze-before-execution order. As already stated, neither local
Git history nor a later branch push authenticates external preregistration.
