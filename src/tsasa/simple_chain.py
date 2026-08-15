"""Named POBAX Simple Chain dynamic-closure diagnostic."""

from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import sha256

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import jax
import jax.numpy as jnp
import numpy as np

from .episode_cs import triage_repair, validate_prefix_code_lengths
from .programs import simple_chain_programs


@dataclass(frozen=True)
class ChainBatch:
    rewards: np.ndarray
    public_sha256: str

    def __len__(self) -> int:
        return int(self.rewards.shape[0])


def sample_chain(*, episodes: int, seed: int, length: int = 10) -> ChainBatch:
    if episodes < 1 or length < 1:
        raise ValueError("episodes and length must be positive")
    from pobax.envs.jax.simple_chain import SimpleChain

    env = SimpleChain(n=length, reward_in_obs=False)
    params = env.default_params
    reset_many = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step_many = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    keys = jax.random.split(jax.random.PRNGKey(seed & 0xFFFFFFFF), episodes)
    observation, state = reset_many(keys, params)
    if not bool(np.all(np.asarray(jax.device_get(observation)) == 1)):
        raise RuntimeError("Simple Chain public observation changed at reset")
    rewards = []
    for step in range(1, length + 1):
        keys = jax.random.split(jax.random.PRNGKey((seed + step) & 0xFFFFFFFF), episodes)
        action = jnp.zeros((episodes,), dtype=jnp.int32)
        observation, state, reward, done, _ = step_many(keys, state, action, params)
        if not bool(np.all(np.asarray(jax.device_get(observation)) == 1)):
            raise RuntimeError("Simple Chain exposed a nonconstant public observation")
        if step < length and bool(np.asarray(jax.device_get(done)).any()):
            raise RuntimeError("Simple Chain terminated early")
        if step == length and not bool(np.asarray(jax.device_get(done)).all()):
            raise RuntimeError("Simple Chain failed to terminate at its declared length")
        rewards.append(np.asarray(jax.device_get(reward), dtype=float))
    matrix = np.stack(rewards, axis=1)
    digest = sha256(b"TSASA-POBAX-SIMPLE-CHAIN-v1\0")
    digest.update(matrix.astype(np.float32).tobytes())
    return ChainBatch(matrix, digest.hexdigest())


def _fit_probabilities(batch: ChainBatch, *, clock: bool, pseudocount: float = 0.5):
    if clock:
        positives = batch.rewards.sum(axis=0)
        totals = np.full(batch.rewards.shape[1], len(batch), dtype=float)
    else:
        positives = np.asarray([batch.rewards.sum()], dtype=float)
        totals = np.asarray([batch.rewards.size], dtype=float)
    return (positives + pseudocount) / (totals + 2.0 * pseudocount)


def _episode_gains(
    proposal: ChainBatch,
    verification: ChainBatch,
) -> np.ndarray:
    current = _fit_probabilities(proposal, clock=False)[0]
    clock = _fit_probabilities(proposal, clock=True)
    baseline_loss = np.mean((current - verification.rewards) ** 2, axis=1)
    clock_loss = np.mean((clock[None, :] - verification.rewards) ** 2, axis=1)
    return baseline_loss - clock_loss


def run_simple_chain(
    *,
    seed: int,
    proposal_episodes: int = 4096,
    verification_episodes: int = 32768,
) -> dict[str, object]:
    programs = simple_chain_programs(10)
    validate_prefix_code_lengths([program.code_length_bits for program in programs])
    proposal = sample_chain(episodes=proposal_episodes, seed=seed ^ 0x50524F50)
    verification = sample_chain(episodes=verification_episodes, seed=seed ^ 0x56455249)
    gains = _episode_gains(proposal, verification)
    clock = next(program for program in programs if program.kind == "elapsed_clock")
    decision = triage_repair(
        gains,
        lower_bound=-1.0,
        upper_bound=1.0,
        delta=0.01,
        code_length_bits=clock.code_length_bits,
        declared_probe_count=1,
        retain_tolerance=0.005,
        repair_tolerance=0.02,
        minimum_episodes=512,
    )
    current_reward_loss = float(
        np.mean((_fit_probabilities(proposal, clock=False)[0] - verification.rewards) ** 2)
    )
    clock_reward_loss = float(
        np.mean((_fit_probabilities(proposal, clock=True)[None, :] - verification.rewards) ** 2)
    )
    return {
        "schema": "tsasa-simple-chain-v1",
        "pobax_task": "simple_chain",
        "proposal_episodes": len(proposal),
        "verification_episodes": len(verification),
        "proposal_public_sha256": proposal.public_sha256,
        "verification_public_sha256": verification.public_sha256,
        "public_observation_alphabet_size": 1,
        "next_observation_brier_loss": {
            "current_observation": 0.0,
            "elapsed_clock": 0.0
        },
        "next_reward_brier_loss": {
            "current_observation": current_reward_loss,
            "elapsed_clock": clock_reward_loss,
        },
        "mean_episode_gain": float(np.mean(gains)),
        "clock_program": clock.as_dict(),
        "decision": decision.as_dict(),
        "interpretation": "observation prediction is sufficient but reward-inclusive dynamic closure requires a clock",
    }
