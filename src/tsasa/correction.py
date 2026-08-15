"""Independent confirmatory correction following the failed v0.1 gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .benchmark import run_tmaze_correction_matrix
from .canonical import file_sha256, object_sha256
from .receipts import ReceiptChain


def _method(matrix: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in matrix["methods"] if row["method"] == name)


def _gates(protocol: dict[str, Any], matrix: dict[str, object]) -> dict[str, object]:
    limits = protocol["primary_gates"]
    ts = _method(matrix, "ts-certified-persistent-cue-ppo")
    current = _method(matrix, "current-observation-ppo")
    oracle = _method(matrix, "oracle-public-perfect-memory-ppo")
    gru = _method(matrix, "gru-ppo")
    ts_success = float(ts["aggregate"]["mean_success_rate"])
    current_success = float(current["aggregate"]["mean_success_rate"])
    oracle_success = float(oracle["aggregate"]["mean_success_rate"])
    gru_success = float(gru["aggregate"]["mean_success_rate"])
    individual = [float(run["evaluation"]["success_rate"]) for run in ts["runs"]]
    checks = {
        "ts_mean_success": {
            "value": ts_success,
            "threshold": limits["ts_mean_success_at_least"],
            "passed": ts_success >= limits["ts_mean_success_at_least"],
        },
        "ts_minus_current": {
            "value": ts_success - current_success,
            "threshold": limits["ts_minus_current_success_at_least"],
            "passed": ts_success - current_success >= limits["ts_minus_current_success_at_least"],
        },
        "ts_oracle_gap": {
            "value": oracle_success - ts_success,
            "threshold": limits["ts_oracle_gap_at_most"],
            "passed": oracle_success - ts_success <= limits["ts_oracle_gap_at_most"],
        },
        "ts_gru_gap": {
            "value": gru_success - ts_success,
            "threshold": limits["ts_gru_gap_at_most"],
            "passed": gru_success - ts_success <= limits["ts_gru_gap_at_most"],
        },
        "individual_ts_seeds": {
            "value": sum(value >= 0.90 for value in individual),
            "threshold": limits["ts_individual_seeds_at_or_above_0_90_at_least"],
            "passed": sum(value >= 0.90 for value in individual)
            >= limits["ts_individual_seeds_at_or_above_0_90_at_least"],
        },
    }
    return {
        "schema": "tsasa-correction-gates-v1",
        "checks": checks,
        "passed": all(bool(value["passed"]) for value in checks.values()),
    }


def run_correction(protocol_path: str | Path, *, progress: bool = True) -> dict[str, object]:
    path = Path(protocol_path)
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "tsasa-confirmatory-correction-protocol-v1":
        raise ValueError("unexpected correction protocol")
    matrix = run_tmaze_correction_matrix(
        seeds=tuple(protocol["evaluation_seeds"]),
        total_steps=int(protocol["total_steps"]),
        progress=progress,
    )
    gates = _gates(protocol, matrix)
    chain = ReceiptChain()
    chain.append(
        "failed-parent-bound",
        {
            "parent_sealed_result_sha256": protocol["parent_sealed_result_sha256"],
            "parent_status": "primary-gates-failed",
        },
    )
    chain.append(
        "correction-protocol-frozen",
        {"protocol_file_sha256": file_sha256(path)},
    )
    chain.append(
        "correction-policy-evaluation",
        {
            "matrix_result_sha256": matrix["result_sha256"],
            "matrix_scientific_sha256": matrix["scientific_sha256"],
        },
    )
    chain.append(
        "correction-gates",
        {
            "passed": gates["passed"],
            "evidence_sha256": object_sha256(gates, domain="TSASA-CORRECTION-GATES-v1"),
        },
    )
    unsigned = {
        "schema": "tsasa-confirmatory-correction-result-v1",
        "protocol_file_sha256": file_sha256(path),
        "protocol": protocol,
        "parent_sealed_result_sha256": protocol["parent_sealed_result_sha256"],
        "policy_matrix": matrix,
        "primary_gates": gates,
        "receipt_chain": chain.as_dict(),
    }
    return {
        **unsigned,
        "result_sha256": object_sha256(unsigned, domain="TSASA-CORRECTION-RESULT-v1"),
    }
