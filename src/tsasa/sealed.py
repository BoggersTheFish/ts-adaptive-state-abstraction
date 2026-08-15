"""Sealed end-to-end evaluation orchestration."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .ablations import confidence_ablation, pricing_ablation, retirement_ablation
from .benchmark import run_tmaze_matrix
from .canonical import file_sha256, object_sha256
from .lifecycle import run_switching_lifecycle
from .receipts import ReceiptChain, verify_chain_dict
from .rocksample import run_rocksample_matrix, run_rocksample_verifier
from .simple_chain import run_simple_chain
from .tmaze_verifier import run_standard_verifier


def _method(matrix: dict[str, object], name: str) -> dict[str, object]:
    for row in matrix["methods"]:
        if row["method"] == name:
            return row
    raise KeyError(name)


def evaluate_gates(
    protocol: dict[str, Any],
    *,
    verifier: dict[str, object],
    matrix: dict[str, object],
    lifecycle: dict[str, object],
    tamper_rejected: bool,
) -> dict[str, object]:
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

    b_epoch = lifecycle["epochs"]["B_null"]
    b_decision = b_epoch["candidates"][0]["decision"]["decision"]
    restoration = lifecycle["receipt_chain"]["receipts"][-1]["kind"] == "program-restored"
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
        "selected_program": {
            "value": None if verifier["selected_program"] is None else verifier["selected_program"]["name"],
            "threshold": limits["selected_program"],
            "passed": verifier["selected_program"] is not None
            and verifier["selected_program"]["name"] == limits["selected_program"],
        },
        "retirement": {
            "value": b_decision,
            "threshold": "retain-baseline / retire-memory",
            "passed": b_decision == "retain",
        },
        "restoration": {
            "value": restoration,
            "threshold": True,
            "passed": restoration,
        },
        "tamper_rejection": {
            "value": tamper_rejected,
            "threshold": True,
            "passed": tamper_rejected,
        },
    }
    return {
        "schema": "tsasa-primary-gates-v1",
        "checks": checks,
        "passed": all(bool(check["passed"]) for check in checks.values()),
    }


def run_sealed(protocol_path: str | Path, *, progress: bool = True) -> dict[str, object]:
    protocol_file = Path(protocol_path)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("schema") != "tsasa-sealed-evaluation-protocol-v2":
        raise ValueError("only frozen evaluation protocol v2 is accepted")
    protocol_hash = file_sha256(protocol_file)

    verifier_seed = int(protocol["verifier_seed"])
    simple_chain = run_simple_chain(seed=verifier_seed ^ 0x53494D50)
    tmaze_verifier = run_standard_verifier(seed=verifier_seed)
    tmaze_matrix = run_tmaze_matrix(
        seeds=tuple(protocol["evaluation_seeds"]),
        status="sealed-evaluation",
        total_steps=int(protocol["policy_total_steps"]),
        progress=progress,
    )
    lifecycle = run_switching_lifecycle(seed=int(protocol["lifecycle_seed"]))
    rock_verifier = run_rocksample_verifier(seed=verifier_seed ^ 0x524F434B)
    rock_matrix = run_rocksample_matrix(
        seeds=tuple(protocol["rocksample_seeds"]),
        status="sealed-evaluation",
        progress=progress,
    )

    confidence = confidence_ablation(trials=200, seed=verifier_seed ^ 0x41424C41)
    pricing = pricing_ablation(tmaze_verifier)
    retirement = retirement_ablation(lifecycle)
    ablations = {
        "schema": "tsasa-ablation-suite-v1",
        "confidence": confidence,
        "pricing": pricing,
        "retirement": retirement,
    }

    inner_chain = lifecycle["receipt_chain"]
    tampered = copy.deepcopy(inner_chain)
    tampered["receipts"][0]["payload"]["active_program"]["name"] = "tampered"
    tamper_rejected = not verify_chain_dict(tampered)
    gates = evaluate_gates(
        protocol,
        verifier=tmaze_verifier,
        matrix=tmaze_matrix,
        lifecycle=lifecycle,
        tamper_rejected=tamper_rejected,
    )

    chain = ReceiptChain()
    chain.append("protocol-frozen", {"file_sha256": protocol_hash, "schema": protocol["schema"]})
    for kind, value, domain in (
        ("simple-chain-diagnostic", simple_chain, "TSASA-SIMPLE-CHAIN-EVIDENCE-v1"),
        ("tmaze-representation-authority", tmaze_verifier, "TSASA-TMAZE-VERIFIER-EVIDENCE-v1"),
        ("tmaze-policy-evaluation", tmaze_matrix, "TSASA-TMAZE-MATRIX-EVIDENCE-v1"),
        ("switching-lifecycle", lifecycle, "TSASA-LIFECYCLE-EVIDENCE-v1"),
        ("rocksample-representation-authority", rock_verifier, "TSASA-ROCK-VERIFIER-EVIDENCE-v1"),
        ("rocksample-policy-evaluation", rock_matrix, "TSASA-ROCK-MATRIX-EVIDENCE-v1"),
        ("mechanism-ablations", ablations, "TSASA-ABLATIONS-EVIDENCE-v1"),
        ("primary-gates", gates, "TSASA-GATES-EVIDENCE-v1"),
    ):
        chain.append(kind, {"evidence_sha256": object_sha256(value, domain=domain)})

    unsigned = {
        "schema": "tsasa-sealed-result-v1",
        "protocol_file_sha256": protocol_hash,
        "protocol": protocol,
        "simple_chain": simple_chain,
        "tmaze_verifier": tmaze_verifier,
        "tmaze_policy_matrix": tmaze_matrix,
        "switching_lifecycle": lifecycle,
        "rocksample_verifier": rock_verifier,
        "rocksample_policy_matrix": rock_matrix,
        "ablations": ablations,
        "tamper_test": {"mutation": "first lifecycle receipt program name", "rejected": tamper_rejected},
        "primary_gates": gates,
        "receipt_chain": chain.as_dict(),
    }
    return {
        **unsigned,
        "result_sha256": object_sha256(unsigned, domain="TSASA-SEALED-RESULT-v1"),
    }
