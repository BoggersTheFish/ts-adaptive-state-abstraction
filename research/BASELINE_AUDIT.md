# Baseline audit — independent execution, 26 October 2026

Source: GitHub `BoggersTheFish/ts-adaptive-state-abstraction`, base commit
`2f961ef6a79a38578f23792bed169c0967818550`. Branch `research/tsasa-v0.3`.
All inherited files remain byte-for-byte unchanged. New work is under research/.

## Verified facts
- Release manifest: all 62 files match. This differs from the old reproduction
  report's description of an earlier 59-file candidate, not an integrity failure.
- Bundled POBAX: `a5e1d62d14e4efe783885b9d4f19cffa2a568eec`.
- Full lockfile installed with signature/checksum/TLS checks retained. Python
  3.12.14 instead of original 3.12.13; JAX/JAXLIB 0.11.0 and NumPy 2.5.2.
- All eight original tests passed. Four deterministic core replays matched
  canonical hashes: Simple Chain, T-Maze, switching lifecycle and RockSample.
- Original tamper script passed; failed parent's integrity=true, claim=false.
- Independently recomputed every T-Maze seed aggregate and all five numeric
  policy gates from seed-level data (not recorded success booleans).
  Parent TS success=.797863188599847, 3/5 good; correction
  TS success=.9999811746987952, 20/20 good. Exact values are in
  `baseline/independent-audit.json`; prose rounding is not a hash input.
- Stored correction scientific projection recomputes to
  `91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d`.
- Parent result remains `c5e0c4bf3aedb8a305db293009c4aed27e67296b35313fb8044c23f75ed84865`;
  correction remains `5874d873c562a0c051efb02c48e8189bfc577a7f009c38f1bd1612a20daed517`.

Full correction training replay completed: all 80 runs, process exit 0, exact
scientific hash match. Its final outcome is recorded in EXPERIMENT_RESULTS.md
and baseline/full-correction-replay.log. Checking a
stored scientific hash alone is NOT a training reproduction.

## Source and methodological weaknesses
1. `verify_artifact`/`verify_correction` trust `primary_gates.passed`, do not
   recompute aggregates/gates, and do not semantically cross-check receipt
   payloads against every evidence object. In-memory diagnostic flips failed
   parent's passed flag and recomputes only its outer result hash: inherited
   verifier accepts it. This is a verified semantic-validation weakness,
   NOT evidence that original records were falsified. New audit recomputes the
   numbers, and new verifier recomputes summaries and can replay every trial.
   Hashes are corruption detection, not signatures or proof of chronology.
2. Prefix length, carrier dimension, logical memory bits and actual wrapper
   storage are distinct. Original retirement ablation calls code bits
   'carrier bit-epochs'; the wrapper retains full padded observations/history.
   An elapsed clock described as bounded is incremented without saturation.
3. The statistical radius is valid under the stated conditional bounded-score
   assumptions but conservative. `estimate_gain` lacks explicit finite-value
   rejection for NaN. Family validation does not enforce unique program names;
   proposal/verification independence is a caller obligation, not runtime proof.
4. Original theorem is an average conditional score guarantee, not hidden-state
   identification, a stationary quotient law, a learned-policy value bound, or
   transfer to new regimes. Re-fitting heads, changing probes and repeated
   lifecycle rounds require explicit error allocation. Original lifecycle uses
   .01 per epoch: a simultaneous lifecycle guarantee needs a union over epochs.
5. Diagnostic EAST and RockSample navigation policies scaffold evidence. Generic
   exploration, online representation changes during PPO and unrestricted
   construction are absent. Fairness of optimizers differs by frozen method;
   this does not isolate architecture alone. Frame stack has a larger input.
6. Only 20 correction training seeds; GRU has three failures and high variance.
   The positive claim is narrow. RockSample's three seeds cannot substantiate
   general control superiority; prediction-price selection misses better reward.
7. Source package __version__ is 0.1.0 while project metadata is 0.2.0.
   Original scripts run_sealed/run_correction overwrite canonical artifacts;
   do not use them for reproduction. scripts/reproduce.py keeps originals safe.

## Unverified claims / external blockers
Zenodo record 21954123 could not be fetched: proxy CONNECT returned HTTP 403.
Thus GitHub-vs-Zenodo byte identity, DOI metadata and publication status are not
independently verified. Domain additions were saved for environment review;
draft save does not apply network policy. Existing literature references were
inspected in source but remote bibliographic checks remain outstanding. No
independent human reproduction, universal POMDP claim, or novelty priority is
established by this automated cycle.

## Research choice
Construct a finite compositional syntax, freeze proposal-selected programs and
heads before fresh verification, and allocate both prediction/control probes
explicitly. Independent final evaluation measures downstream terminal success.
This addresses a real mechanism gap at controlled-task scale, not arbitrary
program synthesis or full partially observable RL. See CONFIDENCE_CONTRACT.md.
