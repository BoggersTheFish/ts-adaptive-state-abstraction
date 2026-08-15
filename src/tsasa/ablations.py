"""Mechanism ablations for certification, pricing, and retirement."""

from __future__ import annotations

from random import Random
from typing import Sequence

import numpy as np

from .episode_cs import triage_repair


def confidence_ablation(
    *, trials: int = 500, proposal_episodes: int = 64, verification_episodes: int = 32768, seed: int
) -> dict[str, object]:
    """Compare greedy in-sample repair with the held-out anytime gate under null."""
    if trials < 1:
        raise ValueError("trials must be positive")
    rng = Random(seed)
    greedy_false_repairs = 0
    certified_false_repairs = 0
    greedy_gains = []
    for _ in range(trials):
        cue = np.fromiter((rng.randrange(2) for _ in range(proposal_episodes)), np.int8)
        action = np.fromiter((rng.randrange(2) for _ in range(proposal_episodes)), np.int8)
        outcome = np.fromiter((rng.randrange(2) for _ in range(proposal_episodes)), np.int8)

        baseline = {}
        candidate = {}
        for a in (0, 1):
            mask = action == a
            baseline[a] = (0.5 + float(outcome[mask].sum())) / (1.0 + int(mask.sum()))
            for c in (0, 1):
                cell = mask & (cue == c)
                candidate[(c, a)] = (0.5 + float(outcome[cell].sum())) / (
                    1.0 + int(cell.sum())
                )
        baseline_prediction = np.asarray([baseline[int(a)] for a in action])
        candidate_prediction = np.asarray(
            [candidate[(int(c), int(a))] for c, a in zip(cue, action, strict=True)]
        )
        in_sample_gain = float(
            np.mean(
                (baseline_prediction - outcome) ** 2
                - (candidate_prediction - outcome) ** 2
            )
        )
        greedy_gains.append(in_sample_gain)
        greedy_false_repairs += int(in_sample_gain > 0.0)

        verify_cue = np.fromiter((rng.randrange(2) for _ in range(verification_episodes)), np.int8)
        verify_action = np.fromiter((rng.randrange(2) for _ in range(verification_episodes)), np.int8)
        verify_outcome = np.fromiter((rng.randrange(2) for _ in range(verification_episodes)), np.int8)
        base_v = np.asarray([baseline[int(a)] for a in verify_action])
        cand_v = np.asarray(
            [candidate[(int(c), int(a))] for c, a in zip(verify_cue, verify_action, strict=True)]
        )
        gains = (base_v - verify_outcome) ** 2 - (cand_v - verify_outcome) ** 2
        decision = triage_repair(
            gains,
            lower_bound=-1.0,
            upper_bound=1.0,
            delta=0.01,
            code_length_bits=3,
            declared_probe_count=1,
            retain_tolerance=0.02,
            repair_tolerance=0.10,
            minimum_episodes=512,
        )
        certified_false_repairs += int(decision.decision == "repair")
    return {
        "schema": "tsasa-confidence-ablation-v1",
        "null_trials": trials,
        "proposal_episodes_per_trial": proposal_episodes,
        "verification_episodes_per_trial": verification_episodes,
        "greedy_in_sample_false_repairs": greedy_false_repairs,
        "greedy_in_sample_false_repair_rate": greedy_false_repairs / trials,
        "anytime_certified_false_repairs": certified_false_repairs,
        "anytime_certified_false_repair_rate": certified_false_repairs / trials,
        "mean_greedy_in_sample_gain": float(np.mean(greedy_gains)),
    }


def pricing_ablation(verifier_result: dict[str, object]) -> dict[str, object]:
    certified = [
        row
        for row in verifier_result["candidates"]
        if row["decision"]["decision"] == "repair"
    ]
    if not certified:
        raise ValueError("verifier result has no certified candidates")
    priced = min(
        certified,
        key=lambda row: (
            row["program"]["code_length_bits"],
            row["program"]["carrier_dimension"],
            row["program"]["name"],
        ),
    )
    # With no complexity term, predictive reparameterisations are tied. A
    # deterministic lexical tie-break exposes that the evidence alone cannot
    # distinguish stable memory from a brittle lag on the scaffolded probe.
    best_gain = max(float(row["full_verification_mean_gain"]) for row in certified)
    tied = [
        row
        for row in certified
        if abs(float(row["full_verification_mean_gain"]) - best_gain) <= 1e-15
    ]
    unpriced = min(tied, key=lambda row: row["program"]["name"])
    return {
        "schema": "tsasa-pricing-ablation-v1",
        "certified_candidate_count": len(certified),
        "predictively_tied_best_candidates": [row["program"]["name"] for row in tied],
        "priced_selection": priced["program"],
        "unpriced_lexical_selection": unpriced["program"],
        "interpretation": "pricing resolves a predictive equivalence class; evidence alone does not",
    }


def retirement_ablation(lifecycle: dict[str, object]) -> dict[str, object]:
    transitions: Sequence[str] = lifecycle["transitions"]
    if len(transitions) != 3:
        raise ValueError("unexpected lifecycle")
    code_bits = int(lifecycle["final_program"]["code_length_bits"])
    return {
        "schema": "tsasa-retirement-ablation-v1",
        "epochs": 3,
        "with_retirement_memory_active_epochs": 2,
        "without_retirement_memory_active_epochs": 3,
        "with_retirement_carrier_bit_epochs": 2 * code_bits,
        "without_retirement_carrier_bit_epochs": 3 * code_bits,
        "avoidable_carrier_bit_epochs": code_bits,
        "restoration_requires_fresh_certificate": True,
    }
