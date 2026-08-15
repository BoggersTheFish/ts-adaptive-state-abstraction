"""Finite, prefix-priced observer-facing state programs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

ProgramKind = Literal[
    "current",
    "lag",
    "frame_stack",
    "persistent_initial",
    "persistent_initial_flipped",
    "elapsed_clock",
    "last_nonzero_per_feature",
    "bayes_rock",
    "oracle",
]


@dataclass(frozen=True, order=True)
class StateProgram:
    code_length_bits: int
    name: str
    kind: ProgramKind
    lag: int = 0
    carrier_dimension: int = 0
    description: str = ""

    @property
    def prior_weight(self) -> float:
        return 2.0 ** (-self.code_length_bits)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def tmaze_programs(maximum_lag: int = 16) -> tuple[StateProgram, ...]:
    if maximum_lag < 1 or maximum_lag > 32:
        raise ValueError("maximum_lag must lie in [1, 32]")
    programs = [
        StateProgram(1, "current-observation", "current", carrier_dimension=0),
        StateProgram(
            3,
            "persistent-initial-cue",
            "persistent_initial",
            carrier_dimension=1,
            description="retain the first public cue bit until episode end",
        ),
        StateProgram(
            4,
            "persistent-initial-cue-flipped",
            "persistent_initial_flipped",
            carrier_dimension=1,
            description="negative-control reparameterisation of the cue",
        ),
    ]
    programs.extend(
        StateProgram(
            7,
            f"fixed-lag-{lag}",
            "lag",
            lag=lag,
            carrier_dimension=4,
            description=f"public observation exactly {lag} steps ago",
        )
        for lag in range(1, maximum_lag + 1)
    )
    return tuple(programs)


def simple_chain_programs(maximum_clock: int = 16) -> tuple[StateProgram, ...]:
    if maximum_clock < 1:
        raise ValueError("maximum_clock must be positive")
    return (
        StateProgram(1, "current-observation", "current", carrier_dimension=0),
        StateProgram(
            3,
            "elapsed-clock",
            "elapsed_clock",
            carrier_dimension=1,
            description=f"bounded elapsed-step clock capped at {maximum_clock}",
        ),
    )


def tmaze_policy_baselines() -> tuple[StateProgram, ...]:
    """Named policy inputs; the frame stack is not a verifier proposal."""
    declared = tmaze_programs()
    return (
        next(item for item in declared if item.kind == "current"),
        next(item for item in declared if item.name == "fixed-lag-11"),
        StateProgram(
            8,
            "fixed-frame-stack-12",
            "frame_stack",
            lag=12,
            carrier_dimension=48,
            description="the previous twelve four-value public observations",
        ),
        next(item for item in declared if item.name == "persistent-initial-cue"),
        StateProgram(
            8,
            "oracle-public-perfect-memory",
            "oracle",
            carrier_dimension=1,
            description="POBAX public perfect-memory control; unavailable to the TS learner",
        ),
    )


def rocksample_programs() -> tuple[StateProgram, ...]:
    return (
        StateProgram(1, "current-observation", "current", carrier_dimension=0),
        StateProgram(
            3,
            "last-rock-observation",
            "last_nonzero_per_feature",
            carrier_dimension=4,
            description="retain the last nonzero public observation for each rock",
        ),
        StateProgram(
            4,
            "bayesian-rock-log-odds",
            "bayes_rock",
            carrier_dimension=4,
            description="bounded public-history Bayes filter over declared sensor law",
        ),
    )
