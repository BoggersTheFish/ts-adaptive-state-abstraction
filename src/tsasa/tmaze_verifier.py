"""Observation-only T-Maze proposal and verifier experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import Literal, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import jax
import jax.numpy as jnp
import numpy as np

from .episode_cs import RepairDecision, triage_repair, validate_prefix_code_lengths
from .programs import StateProgram, tmaze_programs

Regime = Literal["standard", "null", "inverted"]


@dataclass(frozen=True)
class ProbeBatch:
    cues: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray
    public_sha256: str
    regime: Regime

    def __len__(self) -> int:
        return int(self.outcomes.shape[0])


def _hash_probe(cues: np.ndarray, actions: np.ndarray, outcomes: np.ndarray, regime: str) -> str:
    digest = sha256(b"TSASA-POBAX-TMAZE-PROBE-v1\0")
    digest.update(regime.encode("ascii") + b"\0")
    digest.update(np.asarray(cues, dtype=np.int8).tobytes())
    digest.update(np.asarray(actions, dtype=np.int8).tobytes())
    digest.update(np.asarray(outcomes, dtype=np.int8).tobytes())
    return digest.hexdigest()


def sample_probe(
    *,
    episodes: int,
    seed: int,
    hallway_length: int = 10,
    regime: Regime = "standard",
    batch_size: int = 4096,
) -> ProbeBatch:
    """Run the pinned POBAX T-Maze; release public cue/action/outcome only.

    EAST is a declared diagnostic probe, not the downstream learned policy.
    It moves to the public junction, where a uniformly random public action is
    evaluated. The latent POBAX state never enters candidate or score code.
    """
    if episodes < 1 or batch_size < 1:
        raise ValueError("episodes and batch_size must be positive")
    if regime not in ("standard", "null", "inverted"):
        raise ValueError("unknown regime")
    from pobax.envs.jax.tmaze import TMaze

    env = TMaze(hallway_length=hallway_length, perfect_memory=False)
    params = env.default_params
    reset_many = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step_many = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    public_rng = Random(seed ^ 0x544D415A4550524F)
    base_key = jax.random.PRNGKey(seed & 0xFFFFFFFF)
    cues_parts: list[np.ndarray] = []
    actions_parts: list[np.ndarray] = []
    outcomes_parts: list[np.ndarray] = []

    generated = 0
    batch_index = 0
    while generated < episodes:
        width = min(batch_size, episodes - generated)
        batch_key = jax.random.fold_in(base_key, batch_index)
        keys = jax.random.split(jax.random.fold_in(batch_key, 0), width)
        observation, state = reset_many(keys, params)
        cue = np.asarray(jax.device_get(observation[:, 0]), dtype=np.int8)
        for public_step in range(1, hallway_length + 2):
            keys = jax.random.split(jax.random.fold_in(batch_key, public_step), width)
            east = jnp.full((width,), 2, dtype=jnp.int32)
            observation, state, reward, done, _ = step_many(keys, state, east, params)
            if bool(np.asarray(jax.device_get(done)).any()):
                raise RuntimeError("diagnostic probe terminated before the junction")
        junction = np.asarray(jax.device_get(observation[:, 2]), dtype=float)
        if not bool(np.all(junction > 0.5)):
            raise RuntimeError("diagnostic probe did not reach the public junction")

        actions = np.fromiter((public_rng.randrange(2) for _ in range(width)), np.int8)
        keys = jax.random.split(jax.random.fold_in(batch_key, hallway_length + 2), width)
        _, _, reward, done, _ = step_many(
            keys, state, jnp.asarray(actions, dtype=jnp.int32), params
        )
        if not bool(np.asarray(jax.device_get(done)).all()):
            raise RuntimeError("junction action did not terminate the episode")
        standard = (np.asarray(jax.device_get(reward), dtype=float) > 0.0).astype(np.int8)
        if regime == "standard":
            outcomes = standard
        elif regime == "inverted":
            outcomes = 1 - standard
        else:
            outcomes = np.fromiter((public_rng.randrange(2) for _ in range(width)), np.int8)
        cues_parts.append(cue)
        actions_parts.append(actions)
        outcomes_parts.append(outcomes)
        generated += width
        batch_index += 1

    cues = np.concatenate(cues_parts)
    actions = np.concatenate(actions_parts)
    outcomes = np.concatenate(outcomes_parts)
    return ProbeBatch(
        cues=cues,
        actions=actions,
        outcomes=outcomes,
        public_sha256=_hash_probe(cues, actions, outcomes, regime),
        regime=regime,
    )


def encode_program(program: StateProgram, cues: np.ndarray, *, hallway_length: int = 10) -> np.ndarray:
    if program.kind == "current":
        return np.zeros_like(cues, dtype=np.int8)
    if program.kind == "persistent_initial":
        return np.asarray(cues, dtype=np.int8)
    if program.kind == "persistent_initial_flipped":
        return 1 - np.asarray(cues, dtype=np.int8)
    if program.kind == "lag":
        if program.lag == hallway_length + 1:
            return np.asarray(cues, dtype=np.int8)
        if program.lag <= hallway_length:
            return np.full_like(cues, 2, dtype=np.int8)  # public hallway symbol
        return np.full_like(cues, 3, dtype=np.int8)  # declared missing symbol
    raise ValueError(f"program is not a T-Maze verifier candidate: {program.kind}")


@dataclass(frozen=True)
class FrozenRewardHead:
    program: StateProgram
    probabilities: tuple[tuple[int, int, float], ...]
    proposal_sha256: str
    proposal_episodes: int

    def predict(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        table = {(state, action): probability for state, action, probability in self.probabilities}
        return np.fromiter(
            (table.get((int(state), int(action)), 0.5) for state, action in zip(states, actions, strict=True)),
            dtype=float,
            count=len(states),
        )


def fit_reward_head(program: StateProgram, batch: ProbeBatch, *, pseudocount: float = 0.5) -> FrozenRewardHead:
    states = encode_program(program, batch.cues)
    rows: list[tuple[int, int, float]] = []
    for state in sorted(int(item) for item in np.unique(states)):
        for action in (0, 1):
            mask = (states == state) & (batch.actions == action)
            probability = (pseudocount + float(batch.outcomes[mask].sum())) / (
                2.0 * pseudocount + int(mask.sum())
            )
            rows.append((state, action, probability))
    return FrozenRewardHead(program, tuple(rows), batch.public_sha256, len(batch))


def brier_gains(
    baseline: FrozenRewardHead,
    candidate: FrozenRewardHead,
    batch: ProbeBatch,
) -> np.ndarray:
    baseline_states = encode_program(baseline.program, batch.cues)
    candidate_states = encode_program(candidate.program, batch.cues)
    baseline_prediction = baseline.predict(baseline_states, batch.actions)
    candidate_prediction = candidate.predict(candidate_states, batch.actions)
    outcome = batch.outcomes.astype(float)
    return (baseline_prediction - outcome) ** 2 - (candidate_prediction - outcome) ** 2


def verification_checkpoints(maximum_episodes: int) -> tuple[int, ...]:
    if maximum_episodes < 512:
        raise ValueError("maximum_episodes must be at least 512")
    checkpoints: list[int] = []
    current = 512
    while current < maximum_episodes:
        checkpoints.append(current)
        current *= 2
    checkpoints.append(maximum_episodes)
    return tuple(sorted(set(checkpoints)))


def _first_decision(
    gains: Sequence[float],
    program: StateProgram,
    *,
    maximum_episodes: int,
    delta: float,
    retain_tolerance: float,
    repair_tolerance: float,
) -> RepairDecision:
    final: RepairDecision | None = None
    for count in verification_checkpoints(maximum_episodes):
        final = triage_repair(
            gains[:count],
            lower_bound=-1.0,
            upper_bound=1.0,
            delta=delta,
            code_length_bits=program.code_length_bits,
            declared_probe_count=1,
            retain_tolerance=retain_tolerance,
            repair_tolerance=repair_tolerance,
            minimum_episodes=512,
        )
        if final.decision != "wait":
            return final
    assert final is not None
    return final


def verify_family(
    *,
    proposal: ProbeBatch,
    verification: ProbeBatch,
    programs: Sequence[StateProgram] | None = None,
    delta: float = 0.01,
    retain_tolerance: float = 0.02,
    repair_tolerance: float = 0.10,
) -> dict[str, object]:
    declared = tuple(tmaze_programs() if programs is None else programs)
    validate_prefix_code_lengths([program.code_length_bits for program in declared])
    baseline_program = next(program for program in declared if program.kind == "current")
    baseline = fit_reward_head(baseline_program, proposal)
    rows: list[dict[str, object]] = []
    certified: list[tuple[StateProgram, RepairDecision]] = []
    for program in declared:
        if program.kind == "current":
            continue
        head = fit_reward_head(program, proposal)
        gains = brier_gains(baseline, head, verification)
        decision = _first_decision(
            gains,
            program,
            maximum_episodes=len(verification),
            delta=delta,
            retain_tolerance=retain_tolerance,
            repair_tolerance=repair_tolerance,
        )
        row = {
            "program": program.as_dict(),
            "decision": decision.as_dict(),
            "full_verification_mean_gain": float(np.mean(gains)),
        }
        rows.append(row)
        if decision.decision == "repair":
            certified.append((program, decision))

    selected: StateProgram | None = None
    selected_decision: RepairDecision | None = None
    if certified:
        selected, selected_decision = min(
            certified,
            key=lambda item: (
                item[0].code_length_bits,
                item[0].carrier_dimension,
                item[0].name,
            ),
        )
    return {
        "schema": "tsasa-tmaze-verifier-v1",
        "proposal": {
            "episodes": len(proposal),
            "public_sha256": proposal.public_sha256,
            "regime": proposal.regime,
        },
        "verification": {
            "episodes": len(verification),
            "public_sha256": verification.public_sha256,
            "regime": verification.regime,
        },
        "delta": delta,
        "retain_tolerance": retain_tolerance,
        "repair_tolerance": repair_tolerance,
        "candidates": rows,
        "selected_program": None if selected is None else selected.as_dict(),
        "selected_decision": None if selected_decision is None else selected_decision.as_dict(),
    }


def run_standard_verifier(
    *,
    seed: int,
    proposal_episodes: int = 8192,
    verification_episodes: int = 32768,
) -> dict[str, object]:
    proposal = sample_probe(episodes=proposal_episodes, seed=seed ^ 0x50524F50)
    verification = sample_probe(episodes=verification_episodes, seed=seed ^ 0x56455249)
    return verify_family(proposal=proposal, verification=verification)
