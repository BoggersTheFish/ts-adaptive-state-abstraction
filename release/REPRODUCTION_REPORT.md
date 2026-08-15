# Automated reproduction report

Date: 2026-08-14  
Release candidate: TS Adaptive State Abstraction v0.2.0

## Scope

This report records an automated hostile replay from a clean extraction of the
release-candidate archive. It is not an independent-human reproduction and is
not represented as one.

## Environment

- Linux 6.18.35, x86-64
- 9 exposed AMD EPYC 9V74 CPU cores; CPU-only JAX execution
- Python 3.12.13
- JAX/JAXLIB 0.11.0
- NumPy 2.5.2
- POBAX upstream commit
  `a5e1d62d14e4efe783885b9d4f19cffa2a568eec`, materialized from the bundled
  Git history

## Procedure and results

The candidate archive was extracted into a new temporary directory. POBAX was
cloned from `external/pobax-a5e1d62.bundle`; no pre-existing project checkout
was placed on `PYTHONPATH`.

The following checks passed:

1. The bundled POBAX checkout resolved to the pinned commit.
2. The fail-closed release manifest verified all 59 files in that candidate.
3. All 8 unit tests passed.
4. Deterministic replays of Simple Chain, the T-Maze verifier, the
   repair/retire/restore lifecycle, and the RockSample verifier matched the
   sealed artifact.
5. In-memory tampering of representative evidence and receipt fields was
   rejected.
6. The full confirmatory correction was recomputed: 4 agents x 20 untouched
   seeds x 1,000,000 PPO environment steps. Its scientific projection matched
   the sealed SHA-256 exactly:

   `91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d`

The replay process exited successfully with `reproduction: PASS`.

## Post-replay release changes

After the full replay, only documentation, citation metadata, this report, and
release-inventory bookkeeping were changed. No source, protocol, frozen
configuration, test, or scientific artifact was modified. The final archive
is subjected again to manifest verification, tests, deterministic replay, and
tamper rejection before publication.

## Interpretation boundary

This establishes byte-level reproducibility of the declared scientific
projection on the recorded CPU/JAX stack. It does not establish numerical
identity on every architecture, independent confirmation by another person,
or validity outside the declared finite program and benchmark families.
