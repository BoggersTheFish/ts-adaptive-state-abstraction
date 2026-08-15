"""Repair, retirement, and receipt-backed restoration across regimes."""

from __future__ import annotations

from .canonical import object_sha256
from .programs import StateProgram, tmaze_programs
from .receipts import ReceiptChain
from .tmaze_verifier import sample_probe, verify_family


def _candidate_row(result: dict[str, object], name: str) -> dict[str, object]:
    for row in result["candidates"]:
        if row["program"]["name"] == name:
            return row
    raise KeyError(name)


def run_switching_lifecycle(
    *,
    seed: int,
    proposal_episodes: int = 8192,
    standard_verification_episodes: int = 32768,
    null_verification_episodes: int = 262144,
) -> dict[str, object]:
    """Standard cue relation -> null relation -> original relation.

    The public observation/action process is unchanged. Only the declared
    terminal reward relation changes. A return to the original constraint does
    not silently resurrect state: fresh evidence must certify restoration, and
    the restored program identity must match the earlier repair receipt.
    """
    all_programs = tmaze_programs()
    current = next(program for program in all_programs if program.kind == "current")
    persistent = next(
        program for program in all_programs if program.name == "persistent-initial-cue"
    )
    chain = ReceiptChain()
    chain.append(
        "lifecycle-genesis",
        {
            "active_program": current.as_dict(),
            "declared_regimes": ["standard", "null", "standard-return"],
        },
    )

    epoch_a = verify_family(
        proposal=sample_probe(
            episodes=proposal_episodes, seed=seed ^ 0xA001, regime="standard"
        ),
        verification=sample_probe(
            episodes=standard_verification_episodes,
            seed=seed ^ 0xA002,
            regime="standard",
        ),
    )
    if epoch_a["selected_program"] is None:
        raise RuntimeError("epoch A did not certify a repair")
    active = StateProgram(**epoch_a["selected_program"])
    repair_receipt = chain.append(
        "repair-authorised",
        {
            "epoch": "A",
            "old_program": current.as_dict(),
            "new_program": active.as_dict(),
            "evidence_sha256": object_sha256(epoch_a, domain="TSASA-EPOCH-EVIDENCE-v1"),
        },
    )

    restricted = (current, persistent)
    epoch_b = verify_family(
        proposal=sample_probe(
            episodes=proposal_episodes, seed=seed ^ 0xB001, regime="null"
        ),
        verification=sample_probe(
            episodes=null_verification_episodes,
            seed=seed ^ 0xB002,
            regime="null",
        ),
        programs=restricted,
    )
    b_row = _candidate_row(epoch_b, persistent.name)
    if b_row["decision"]["decision"] != "retain":
        raise RuntimeError("null epoch did not certify that memory gain is immaterial")
    chain.append(
        "distinction-retired",
        {
            "epoch": "B",
            "old_program": active.as_dict(),
            "new_program": current.as_dict(),
            "reason": "material_episode_gain_ruled_out",
            "evidence_sha256": object_sha256(epoch_b, domain="TSASA-EPOCH-EVIDENCE-v1"),
            "prior_repair_receipt": repair_receipt["hash"],
        },
    )
    active = current

    # Search is restricted to the current program and the exact prior repair.
    # This operationalizes restoration rather than discovering a fresh family.
    epoch_c = verify_family(
        proposal=sample_probe(
            episodes=proposal_episodes, seed=seed ^ 0xC001, regime="standard"
        ),
        verification=sample_probe(
            episodes=standard_verification_episodes,
            seed=seed ^ 0xC002,
            regime="standard",
        ),
        programs=restricted,
    )
    if epoch_c["selected_program"] is None:
        raise RuntimeError("return epoch did not certify restoration")
    restored = StateProgram(**epoch_c["selected_program"])
    if restored != persistent:
        raise RuntimeError("return epoch selected a program other than the receipted repair")
    chain.append(
        "program-restored",
        {
            "epoch": "C",
            "old_program": active.as_dict(),
            "new_program": restored.as_dict(),
            "source_repair_receipt": repair_receipt["hash"],
            "fresh_evidence_sha256": object_sha256(
                epoch_c, domain="TSASA-EPOCH-EVIDENCE-v1"
            ),
        },
    )
    return {
        "schema": "tsasa-switching-lifecycle-v1",
        "epochs": {"A_standard": epoch_a, "B_null": epoch_b, "C_return": epoch_c},
        "transitions": [
            "current-observation -> persistent-initial-cue",
            "persistent-initial-cue -> current-observation",
            "current-observation -> persistent-initial-cue (receipt-backed)",
        ],
        "final_program": restored.as_dict(),
        "receipt_chain": chain.as_dict(),
    }
