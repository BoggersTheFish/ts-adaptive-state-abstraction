# Candidate packaging validation

A clean source extraction of the candidate was checked using the already
installed pinned virtual environment. Both inherited trusted manifests, the new
candidate inventory, and the challenge/Tiger evidence-directory hash/semantic
checks passed with exit0. This was a clean-source packaging check, not another
fresh dependency installation or a repeat of all expensive experiments.

The final archive is rebuilt after packaging notes are included and checked
again. Its SHA-256 is supplied beside the archive, rather than embedding a
self-referential archive digest within its own contents. No Git metadata,
credentials, virtual environment, materialized upstream cache or full third-
party reference texts are part of the distributable archive. The pinned upstream
Git bundle and project publication evidence are included.

Full scientific verification scopes remain those in REPRODUCTION_REPORT.md:
all180 historical and260 fresh challenge trials exactly regenerated; all40 fresh
Tiger jobs recorded and the first seed across4 architectures exactly retrained.
The final verdict is conditional on scientific scope/author review, not on an
unresolved execution failure. No release or deposit is created by this archive.
