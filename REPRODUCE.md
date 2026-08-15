# Reproduction guide

## 1. Environment

The sealed runs used Linux, Python 3.12.13, JAX 0.11.0, JAXLIB 0.11.0, NumPy
2.5.2, and CPU execution. The full environment is pinned in
`requirements-pobax-lock.txt`. GPU results are not asserted to be bitwise
identical.

From a clean extraction:

```bash
python3.12 -m venv .repro-venv
. .repro-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-pobax-lock.txt
git clone ./external/pobax-a5e1d62.bundle ./external/pobax
export PYTHONPATH="$PWD/src:$PWD/external/pobax"
```

The bundle resolves to upstream commit
`a5e1d62d14e4efe783885b9d4f19cffa2a568eec`. Confirm it:

```bash
git -C external/pobax rev-parse HEAD
```

## 2. Fail-closed checks

```bash
python scripts/release_manifest.py --verify
python -m unittest discover -s tests -v
python -m tsasa.verify artifacts/sealed/result.json \
  --protocol protocol/evaluation.json --integrity-only
python -m tsasa.verify artifacts/sealed-correction/result.json \
  --protocol protocol/correction_v0_2.json --correction
```

The parent-result verification reports integrity true and claim passed false.
That is expected and required. The correction verification reports both true.

## 3. Deterministic core replay

```bash
python scripts/reproduce.py
```

This regenerates Simple Chain, the T-Maze verifier, the switching lifecycle,
and the RockSample verifier from the frozen seeds, then compares canonical
hashes with the sealed artifact. It does not retrain PPO.

## 4. Full correction replay

The full CPU replay performs 80 independent one-million-step PPO runs and may
take roughly 10-20 minutes on a modern multi-core CPU:

```bash
python scripts/reproduce.py --full-correction
```

Wall-clock fields are intentionally excluded from the scientific projection.
The reproduced scientific hash must equal:

`91268e5b847845d7698a182a9e9067afaa08d941387cb5d77cbb8ddf66e2c27d`.

## 5. Tamper test

```bash
python scripts/tamper_test.py
```

The script changes one byte-equivalent value in an in-memory copy of each
evidence type and requires verification to fail. Source artifacts are never
modified.

## 6. Expected boundaries

- Exact scientific replay assumes the same CPU/JAX numerical stack.
- Timing hashes are not compared.
- The candidate family is declared, not generated without scaffolding.
- RockSample is secondary and intentionally not rerun by `--full-correction`.
- An independent human reproduction has not yet occurred; the included clean
  source-tree replay is automated hostile checking, not social independence.

The completed release-candidate replay is recorded in
`release/REPRODUCTION_REPORT.md`.
