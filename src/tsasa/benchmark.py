"""Frozen T-Maze policy matrix orchestration and aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import mean, stdev
from typing import Sequence

from .canonical import object_sha256, scientific_projection
from .ppo_runner import PPOBudget, run_ppo
from .programs import StateProgram, tmaze_policy_baselines


@dataclass(frozen=True)
class Method:
    name: str
    program: StateProgram | None
    recurrent: bool
    budget: PPOBudget
    role: str


def tmaze_methods(*, total_steps: int = 1_000_000) -> tuple[Method, ...]:
    programs = {program.name: program for program in tmaze_policy_baselines()}
    common = dict(total_steps=total_steps, num_envs=32, num_steps=64, hidden_size=32)
    return (
        Method(
            "current-observation-ppo",
            programs["current-observation"],
            False,
            PPOBudget(**common, learning_rate=2.5e-4, gae_lambda=0.3),
            "memoryless baseline; POBAX-recommended T-Maze optimizer setting",
        ),
        Method(
            "fixed-lag-11-ppo",
            programs["fixed-lag-11"],
            False,
            PPOBudget(**common, learning_rate=2.5e-3, gae_lambda=0.3),
            "development-tuned fixed-history predictive-state baseline",
        ),
        Method(
            "fixed-frame-stack-12-ppo",
            programs["fixed-frame-stack-12"],
            False,
            PPOBudget(**common, learning_rate=2.5e-3, gae_lambda=0.3),
            "development-tuned fixed-frame baseline",
        ),
        Method(
            "ts-certified-persistent-cue-ppo",
            programs["persistent-initial-cue"],
            False,
            PPOBudget(**common, learning_rate=2.5e-3, gae_lambda=0.7),
            "verifier-selected finite state program",
        ),
        Method(
            "oracle-public-perfect-memory-ppo",
            programs["oracle-public-perfect-memory"],
            False,
            PPOBudget(**common, learning_rate=2.5e-4, gae_lambda=0.5),
            "unavailable information upper control; POBAX-documented optimizer setting",
        ),
        Method(
            "gru-ppo",
            None,
            True,
            PPOBudget(**common, learning_rate=2.5e-3, gae_lambda=0.7),
            "POBAX recurrent baseline",
        ),
    )


def _aggregate(runs: Sequence[dict[str, object]]) -> dict[str, object]:
    returns = [float(run["evaluation"]["mean_return"]) for run in runs]
    successes = [float(run["evaluation"]["success_rate"]) for run in runs]
    times = [float(run["wall_seconds"]) for run in runs]
    return {
        "seeds": len(runs),
        "mean_return": mean(returns),
        "seed_standard_deviation_return": stdev(returns) if len(returns) > 1 else 0.0,
        "mean_success_rate": mean(successes),
        "seed_standard_deviation_success": stdev(successes) if len(successes) > 1 else 0.0,
        "total_wall_seconds": sum(times),
        "network_parameter_count": int(runs[0]["network_parameter_count"]),
    }


def run_tmaze_matrix(
    *,
    seeds: Sequence[int],
    status: str,
    total_steps: int = 1_000_000,
    progress: bool = True,
) -> dict[str, object]:
    if status not in ("development", "sealed-evaluation"):
        raise ValueError("status must be development or sealed-evaluation")
    materialized_seeds = tuple(int(seed) for seed in seeds)
    if not materialized_seeds or len(set(materialized_seeds)) != len(materialized_seeds):
        raise ValueError("seeds must be nonempty and distinct")
    methods = tmaze_methods(total_steps=total_steps)
    rows: list[dict[str, object]] = []
    for method in methods:
        runs = []
        for seed in materialized_seeds:
            if progress:
                print(f"[{status}] {method.name} seed={seed}", flush=True)
            runs.append(
                run_ppo(
                    env_name="tmaze_10",
                    seed=seed,
                    budget=method.budget,
                    program=method.program,
                    recurrent=method.recurrent,
                )
            )
        rows.append(
            {
                "method": method.name,
                "role": method.role,
                "program": None if method.program is None else method.program.as_dict(),
                "budget": method.budget.as_dict(),
                "aggregate": _aggregate(runs),
                "runs": runs,
            }
        )
    unsigned = {
        "schema": "tsasa-tmaze-policy-matrix-v1",
        "status": status,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pobax_task": "tmaze_10",
        "pobax_commit": "a5e1d62d14e4efe783885b9d4f19cffa2a568eec",
        "seeds": list(materialized_seeds),
        "methods": rows,
    }
    return {
        **unsigned,
        "result_sha256": object_sha256(unsigned, domain="TSASA-TMAZE-POLICY-MATRIX-v1"),
        "scientific_sha256": object_sha256(
            scientific_projection(unsigned), domain="TSASA-TMAZE-SCIENTIFIC-v1"
        ),
    }


def tmaze_correction_methods(*, total_steps: int = 1_000_000) -> tuple[Method, ...]:
    programs = {program.name: program for program in tmaze_policy_baselines()}
    common = dict(total_steps=total_steps, num_envs=32, num_steps=64, hidden_size=32)
    return (
        Method(
            "current-observation-ppo",
            programs["current-observation"],
            False,
            PPOBudget(**common, learning_rate=2.5e-4, gae_lambda=0.3),
            "unchanged memoryless control",
        ),
        Method(
            "ts-certified-persistent-cue-ppo",
            programs["persistent-initial-cue"],
            False,
            PPOBudget(**common, learning_rate=2.5e-4, gae_lambda=0.5),
            "v0.2 optimizer-aligned certified state program",
        ),
        Method(
            "oracle-public-perfect-memory-ppo",
            programs["oracle-public-perfect-memory"],
            False,
            PPOBudget(**common, learning_rate=2.5e-4, gae_lambda=0.5),
            "unchanged public perfect-memory control",
        ),
        Method(
            "gru-ppo",
            None,
            True,
            PPOBudget(**common, learning_rate=2.5e-3, gae_lambda=0.7),
            "unchanged recurrent control",
        ),
    )


def run_tmaze_correction_matrix(
    *, seeds: Sequence[int], total_steps: int = 1_000_000, progress: bool = True
) -> dict[str, object]:
    materialized_seeds = tuple(int(seed) for seed in seeds)
    if not materialized_seeds or len(set(materialized_seeds)) != len(materialized_seeds):
        raise ValueError("correction seeds must be nonempty and distinct")
    rows = []
    for method in tmaze_correction_methods(total_steps=total_steps):
        runs = []
        for seed in materialized_seeds:
            if progress:
                print(f"[sealed-correction] {method.name} seed={seed}", flush=True)
            runs.append(
                run_ppo(
                    env_name="tmaze_10",
                    seed=seed,
                    budget=method.budget,
                    program=method.program,
                    recurrent=method.recurrent,
                )
            )
        rows.append(
            {
                "method": method.name,
                "role": method.role,
                "program": None if method.program is None else method.program.as_dict(),
                "budget": method.budget.as_dict(),
                "aggregate": _aggregate(runs),
                "runs": runs,
            }
        )
    unsigned = {
        "schema": "tsasa-tmaze-correction-matrix-v1",
        "status": "sealed-confirmatory-correction",
        "pobax_task": "tmaze_10",
        "pobax_commit": "a5e1d62d14e4efe783885b9d4f19cffa2a568eec",
        "seeds": list(materialized_seeds),
        "methods": rows,
    }
    return {
        **unsigned,
        "result_sha256": object_sha256(unsigned, domain="TSASA-TMAZE-CORRECTION-MATRIX-v1"),
        "scientific_sha256": object_sha256(
            scientific_projection(unsigned), domain="TSASA-TMAZE-CORRECTION-SCIENTIFIC-v1"
        ),
    }
