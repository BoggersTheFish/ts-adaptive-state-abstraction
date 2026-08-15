# TS Adaptive State Abstraction v0.2.0

An executable research artifact for verifier-governed state construction under
partial observability.

## Outcome

The primary result is real, but its audit trail matters:

- Sealed v0.1 failed. The certified T-Maze representation reached 79.786% mean
  success over five seeds (3/5 good), below the frozen 90% gate.
- A labeled post-hoc diagnostic isolated PPO optimizer instability.
- A separately frozen v0.2 correction changed only the TS PPO learning
  rate/GAE setting and used 20 new seeds.
- v0.2 passed every gate: 99.998% TS success (20/20 good), 50.195% current
  observation, 99.998% public-memory oracle, and 91.326% GRU (17/20 good).

The TS policy and oracle both use the same 5,861-parameter memoryless policy
class. The logical TS carrier is one bit. The GRU has 8,837 parameters.

This supports a narrow claim: a finite declared history-program family can be
prefix-priced, certified from held-out regenerated episodes, and used for
compact control. It does not establish unrestricted representation discovery,
general POMDP learning, or general intelligence.

## What is implemented

- Episode-regeneration anytime-valid repair/retain/wait gate.
- Prefix-priced T-Maze program family with no latent-state access.
- Common padded policy interface and POBAX PPO baselines.
- POBAX Simple Chain diagnostic.
- Full-action POBAX `tmaze_10` policy training.
- Standard -> null -> standard repair/retire/restore lifecycle.
- POBAX RockSample 5x5 verifier and secondary policy stress test.
- Confidence, pricing, and retirement ablations.
- Domain-separated receipt chains, tamper rejection, and evidence hashes.
- Preserved failed parent protocol plus independent correction protocol.

## Key files

| Path | Purpose |
|---|---|
| `CLAIM.md` | Frozen scope and vocabulary. |
| `paper/main.tex` | Paper source. |
| `output/pdf/TSASA_paper_v0.2.0.pdf` | Rendered paper. |
| `protocol/evaluation.json` | Failed parent sealed protocol. |
| `artifacts/sealed/result.json` | Integrity-valid parent result; claim failed. |
| `protocol/correction_v0_2.json` | Independent confirmatory correction. |
| `artifacts/sealed-correction/result.json` | Integrity-valid passing result. |
| `paper/episode_regeneration_theorem.md` | The theorem and exact boundary. |
| `paper/novelty_matrix.md` | Comparison with adjacent literature. |
| `external/pobax-a5e1d62.bundle` | Pinned upstream POBAX Git bundle. |
| `release/REPRODUCTION_REPORT.md` | Clean extraction and 80-run replay record. |
| `release/manifest.json` | Fail-closed release inventory. |

## Integrity verification

Materialize the pinned upstream checkout first:

```bash
git clone ./external/pobax-a5e1d62.bundle ./external/pobax
```

With dependencies installed, expose both source trees:

```bash
export PYTHONPATH="$PWD/src:$PWD/external/pobax"
```

Verify the failed parent without pretending its claim passed:

```bash
python -m tsasa.verify artifacts/sealed/result.json \
  --protocol protocol/evaluation.json --integrity-only
```

Verify the passing correction:

```bash
python -m tsasa.verify artifacts/sealed-correction/result.json \
  --protocol protocol/correction_v0_2.json --correction
```

Verify every release file:

```bash
python scripts/release_manifest.py --verify
```

Run the test and deterministic replay suite:

```bash
python -m unittest discover -s tests -v
python scripts/reproduce.py
```

See `REPRODUCE.md` for clean-source and full policy replay instructions.

## Canonical hashes

- Failed parent sealed result:
  `c5e0c4bf3aedb8a305db293009c4aed27e67296b35313fb8044c23f75ed84865`
- Passing correction:
  `5874d873c562a0c051efb02c48e8189bfc577a7f009c38f1bd1612a20daed517`
- Correction scientific projection:
  `91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d`
- Correction receipt head:
  `38fac157200a4f900f9cc34ccb8e5145b1d40aeb47ad5dc92df4ac287deff26e`

## License and upstream

TSASA source is MIT licensed. POBAX is distributed in its bundled Git history
under its upstream license and remains unmodified at the pinned commit.
