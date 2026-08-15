"""Anytime-valid paired evidence at independent episode boundaries.

For candidate ``h`` with prefix length ``L(h)``, probe ``c``, and episode
count ``n``, the verifier spends

    delta * 2**(-L(h)) / (C_h * n * (n + 1)).

Conditional Hoeffding, the telescoping sum over ``n``, a union over declared
probes, and Kraft's inequality give a simultaneous event over the finite coded
family and all stopping times. Within-episode observations may be dependent.
The candidate and bounded score must be frozen before verification outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from math import log, sqrt
from typing import Sequence


def kraft_mass(code_lengths_bits: Sequence[int]) -> Fraction:
    if not code_lengths_bits:
        raise ValueError("at least one code length is required")
    if any(not isinstance(length, int) or length < 1 for length in code_lengths_bits):
        raise ValueError("code lengths must be positive integers")
    return sum((Fraction(1, 2**length) for length in code_lengths_bits), Fraction())


def validate_prefix_code_lengths(code_lengths_bits: Sequence[int]) -> Fraction:
    mass = kraft_mass(code_lengths_bits)
    if mass > 1:
        raise ValueError(f"code lengths violate Kraft's inequality: mass={mass}")
    return 1 - mass


def episode_alpha_spend(
    episode_count: int,
    *,
    delta: float,
    code_length_bits: int,
    declared_probe_count: int,
) -> float:
    if episode_count < 1:
        raise ValueError("episode_count must be positive")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie strictly between zero and one")
    if code_length_bits < 1 or declared_probe_count < 1:
        raise ValueError("code length and probe count must be positive")
    return delta * 2.0 ** (-code_length_bits) / (
        declared_probe_count * episode_count * (episode_count + 1)
    )


def anytime_bounded_mean_radius(
    episode_count: int,
    *,
    lower_bound: float,
    upper_bound: float,
    delta: float,
    code_length_bits: int,
    declared_probe_count: int,
) -> float:
    if not lower_bound < upper_bound:
        raise ValueError("lower_bound must be below upper_bound")
    alpha = episode_alpha_spend(
        episode_count,
        delta=delta,
        code_length_bits=code_length_bits,
        declared_probe_count=declared_probe_count,
    )
    width = upper_bound - lower_bound
    return min(width, width * sqrt(log(2.0 / alpha) / (2.0 * episode_count)))


@dataclass(frozen=True)
class AnytimeEstimate:
    episode_count: int
    empirical_gain: float
    radius: float
    lower_confidence_bound: float
    upper_confidence_bound: float
    code_length_bits: int
    prior_weight: float
    pointwise_alpha_spend: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class RepairDecision:
    decision: str
    reason: str
    estimate: AnytimeEstimate | None

    def as_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "estimate": None if self.estimate is None else self.estimate.as_dict(),
        }


def estimate_gain(
    gains: Sequence[float],
    *,
    lower_bound: float,
    upper_bound: float,
    delta: float,
    code_length_bits: int,
    declared_probe_count: int,
) -> AnytimeEstimate:
    values = tuple(float(value) for value in gains)
    if not values:
        raise ValueError("at least one gain is required")
    if any(value < lower_bound or value > upper_bound for value in values):
        raise ValueError("gain escaped the declared bounds")
    count = len(values)
    empirical = sum(values) / count
    radius = anytime_bounded_mean_radius(
        count,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        delta=delta,
        code_length_bits=code_length_bits,
        declared_probe_count=declared_probe_count,
    )
    return AnytimeEstimate(
        episode_count=count,
        empirical_gain=empirical,
        radius=radius,
        lower_confidence_bound=max(lower_bound, empirical - radius),
        upper_confidence_bound=min(upper_bound, empirical + radius),
        code_length_bits=code_length_bits,
        prior_weight=2.0 ** (-code_length_bits),
        pointwise_alpha_spend=episode_alpha_spend(
            count,
            delta=delta,
            code_length_bits=code_length_bits,
            declared_probe_count=declared_probe_count,
        ),
    )


def triage_repair(
    gains: Sequence[float],
    *,
    lower_bound: float,
    upper_bound: float,
    delta: float,
    code_length_bits: int,
    declared_probe_count: int,
    retain_tolerance: float,
    repair_tolerance: float,
    minimum_episodes: int,
) -> RepairDecision:
    if minimum_episodes < 1:
        raise ValueError("minimum_episodes must be positive")
    if not lower_bound <= retain_tolerance <= repair_tolerance <= upper_bound:
        raise ValueError("tolerances must be ordered inside score bounds")
    if len(gains) < minimum_episodes:
        return RepairDecision("wait", "insufficient_episode_support", None)
    estimate = estimate_gain(
        gains,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        delta=delta,
        code_length_bits=code_length_bits,
        declared_probe_count=declared_probe_count,
    )
    if estimate.lower_confidence_bound > repair_tolerance:
        return RepairDecision("repair", "held_out_episode_gain_certified", estimate)
    if estimate.upper_confidence_bound <= retain_tolerance:
        return RepairDecision("retain", "material_episode_gain_ruled_out", estimate)
    return RepairDecision("wait", "confidence_interval_intersects_decision_gap", estimate)
