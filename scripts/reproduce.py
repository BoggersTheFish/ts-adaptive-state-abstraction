#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tsasa.benchmark import run_tmaze_correction_matrix
from tsasa.canonical import object_sha256, scientific_projection
from tsasa.lifecycle import run_switching_lifecycle
from tsasa.rocksample import run_rocksample_verifier
from tsasa.simple_chain import run_simple_chain
from tsasa.tmaze_verifier import run_standard_verifier
from tsasa.verify import verify_artifact, verify_correction


ROOT = Path(__file__).resolve().parents[1]


def _same(label: str, actual: object, expected: object, domain: str) -> None:
    actual_hash = object_sha256(actual, domain=domain)
    expected_hash = object_sha256(expected, domain=domain)
    if actual_hash != expected_hash:
        raise RuntimeError(f"{label} mismatch: {actual_hash} != {expected_hash}")
    print(f"{label}: {actual_hash}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-correction", action="store_true")
    args = parser.parse_args()
    parent = json.loads((ROOT / "artifacts/sealed/result.json").read_text())
    correction = json.loads((ROOT / "artifacts/sealed-correction/result.json").read_text())
    parent_check = verify_artifact(parent, ROOT / "protocol/evaluation.json")
    correction_check = verify_correction(correction, ROOT / "protocol/correction_v0_2.json")
    if not parent_check["integrity_verified"] or parent_check["claim_passed"]:
        raise RuntimeError("failed parent status changed")
    if not correction_check["verified"]:
        raise RuntimeError("correction no longer verifies")

    protocol = parent["protocol"]
    verifier_seed = int(protocol["verifier_seed"])
    _same(
        "simple_chain",
        run_simple_chain(seed=verifier_seed ^ 0x53494D50),
        parent["simple_chain"],
        "TSASA-REPRO-SIMPLE-v1",
    )
    _same(
        "tmaze_verifier",
        run_standard_verifier(seed=verifier_seed),
        parent["tmaze_verifier"],
        "TSASA-REPRO-TMAZE-v1",
    )
    _same(
        "switching_lifecycle",
        run_switching_lifecycle(seed=int(protocol["lifecycle_seed"])),
        parent["switching_lifecycle"],
        "TSASA-REPRO-LIFECYCLE-v1",
    )
    _same(
        "rocksample_verifier",
        run_rocksample_verifier(seed=verifier_seed ^ 0x524F434B),
        parent["rocksample_verifier"],
        "TSASA-REPRO-ROCK-v1",
    )

    if args.full_correction:
        correction_protocol = correction["protocol"]
        replay = run_tmaze_correction_matrix(
            seeds=tuple(correction_protocol["evaluation_seeds"]),
            total_steps=int(correction_protocol["total_steps"]),
        )
        replay_hash = object_sha256(
            scientific_projection(
                {key: value for key, value in replay.items() if key not in {"result_sha256", "scientific_sha256"}}
            ),
            domain="TSASA-TMAZE-CORRECTION-SCIENTIFIC-v1",
        )
        expected = correction["policy_matrix"]["scientific_sha256"]
        if replay_hash != expected:
            raise RuntimeError(f"full correction scientific mismatch: {replay_hash} != {expected}")
        print(f"full_correction_scientific: {replay_hash}")
    print("reproduction: PASS")


if __name__ == "__main__":
    main()
