"""Independent fail-closed verification of TSASA evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .canonical import file_sha256, object_sha256, scientific_projection
from .receipts import verify_chain_dict


def _matrix_hashes(matrix: dict[str, Any], *, rocksample: bool) -> tuple[bool, bool]:
    full = {key: value for key, value in matrix.items() if key not in {"result_sha256", "scientific_sha256"}}
    if rocksample:
        result_domain = "TSASA-ROCKSAMPLE-POLICY-MATRIX-v1"
        science_domain = "TSASA-ROCKSAMPLE-SCIENTIFIC-v1"
    else:
        result_domain = "TSASA-TMAZE-POLICY-MATRIX-v1"
        science_domain = "TSASA-TMAZE-SCIENTIFIC-v1"
    return (
        matrix.get("result_sha256") == object_sha256(full, domain=result_domain),
        matrix.get("scientific_sha256")
        == object_sha256(scientific_projection(full), domain=science_domain),
    )


def verify_artifact(result: dict[str, Any], protocol_path: str | Path) -> dict[str, object]:
    failures = []
    if result.get("schema") != "tsasa-sealed-result-v1":
        failures.append("schema")
    if result.get("protocol_file_sha256") != file_sha256(protocol_path):
        failures.append("protocol_file_sha256")
    unsigned = {key: value for key, value in result.items() if key != "result_sha256"}
    if result.get("result_sha256") != object_sha256(unsigned, domain="TSASA-SEALED-RESULT-v1"):
        failures.append("result_sha256")
    if not verify_chain_dict(result.get("receipt_chain", {})):
        failures.append("receipt_chain")
    if not verify_chain_dict(result.get("switching_lifecycle", {}).get("receipt_chain", {})):
        failures.append("lifecycle_receipt_chain")
    t_full, t_science = _matrix_hashes(result.get("tmaze_policy_matrix", {}), rocksample=False)
    r_full, r_science = _matrix_hashes(result.get("rocksample_policy_matrix", {}), rocksample=True)
    if not t_full:
        failures.append("tmaze_matrix_result_hash")
    if not t_science:
        failures.append("tmaze_matrix_scientific_hash")
    if not r_full:
        failures.append("rocksample_matrix_result_hash")
    if not r_science:
        failures.append("rocksample_matrix_scientific_hash")
    if result.get("tamper_test", {}).get("rejected") is not True:
        failures.append("tamper_test")
    claim_passed = result.get("primary_gates", {}).get("passed") is True
    return {
        "integrity_verified": not failures,
        "claim_passed": claim_passed,
        "verified": not failures and claim_passed,
        "failures": failures,
    }


def verify_correction(result: dict[str, Any], protocol_path: str | Path) -> dict[str, object]:
    failures = []
    if result.get("schema") != "tsasa-confirmatory-correction-result-v1":
        failures.append("schema")
    if result.get("protocol_file_sha256") != file_sha256(protocol_path):
        failures.append("protocol_file_sha256")
    unsigned = {key: value for key, value in result.items() if key != "result_sha256"}
    if result.get("result_sha256") != object_sha256(unsigned, domain="TSASA-CORRECTION-RESULT-v1"):
        failures.append("result_sha256")
    if not verify_chain_dict(result.get("receipt_chain", {})):
        failures.append("receipt_chain")
    matrix = result.get("policy_matrix", {})
    matrix_unsigned = {
        key: value for key, value in matrix.items() if key not in {"result_sha256", "scientific_sha256"}
    }
    if matrix.get("result_sha256") != object_sha256(
        matrix_unsigned, domain="TSASA-TMAZE-CORRECTION-MATRIX-v1"
    ):
        failures.append("matrix_result_sha256")
    if matrix.get("scientific_sha256") != object_sha256(
        scientific_projection(matrix_unsigned), domain="TSASA-TMAZE-CORRECTION-SCIENTIFIC-v1"
    ):
        failures.append("matrix_scientific_sha256")
    claim_passed = result.get("primary_gates", {}).get("passed") is True
    return {
        "integrity_verified": not failures,
        "claim_passed": claim_passed,
        "verified": not failures and claim_passed,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", nargs="?", default="artifacts/sealed/result.json")
    parser.add_argument("--protocol", default="protocol/evaluation.json")
    parser.add_argument("--correction", action="store_true")
    parser.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args(argv)
    result = json.loads(Path(args.artifact).read_text(encoding="utf-8"))
    verification = (
        verify_correction(result, args.protocol)
        if args.correction
        else verify_artifact(result, args.protocol)
    )
    print(json.dumps(verification, indent=2, sort_keys=True))
    required = "integrity_verified" if args.integrity_only else "verified"
    if not verification[required]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
