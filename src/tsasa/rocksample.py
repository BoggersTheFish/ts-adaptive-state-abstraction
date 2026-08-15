"""Bounded POBAX RockSample verifier and secondary policy stress test."""

from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import sha256
from statistics import mean, stdev
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import jax
import jax.numpy as jnp
import numpy as np

from .canonical import object_sha256, scientific_projection
from .episode_cs import triage_repair, validate_prefix_code_lengths
from .ppo_runner import PPOBudget, run_ppo
from .programs import StateProgram, rocksample_programs


@dataclass(frozen=True)
class RockProbeBatch:
    sensors: np.ndarray
    target_rocks: np.ndarray
    outcomes: np.ndarray
    navigation_steps: np.ndarray
    public_sha256: str
    map_sha256: str

    def __len__(self) -> int:
        return int(self.outcomes.shape[0])


def sample_rock_probe(
    *,
    episodes: int,
    map_seed: int,
    episode_seed: int,
    checks: int = 3,
) -> RockProbeBatch:
    """Check a public target, navigate from public position, then sample it.

    Candidate code receives only signed check observations, target identity,
    navigation length, and sample outcome. Hidden rock morality is confined to
    the POBAX environment transition and never released.
    """
    if episodes < 1 or checks < 1:
        raise ValueError("episodes and checks must be positive")
    from pathlib import Path

    from pobax.definitions import ROOT_DIR
    from pobax.envs.jax.rocksample import RockSample

    config = Path(ROOT_DIR, "envs", "configs", "rocksample_5_5_config.json")
    env = RockSample(jax.random.PRNGKey(map_seed & 0xFFFFFFFF), config_path=config)
    params = env.default_params
    rock_positions = jnp.asarray(env.rock_positions)
    map_host = np.asarray(jax.device_get(rock_positions), dtype=np.int8)
    map_digest = sha256(b"TSASA-ROCKSAMPLE-MAP-v1\0" + map_host.tobytes()).hexdigest()

    def one_episode(key: jax.Array):
        reset_key, target_key, *step_keys = jax.random.split(key, checks + 4)
        obs, state = env.reset(reset_key, params)
        target = jax.random.randint(target_key, (), 0, env.k)
        sensor_values = []
        for index in range(checks):
            obs, state, _, done, _ = env.step(
                step_keys[index], state, target + 5, params
            )
            sensor_values.append(obs[-env.k + target])
            if index == 0:
                unexpected_done = done
            else:
                unexpected_done = unexpected_done | done

        def condition(carry):
            _, _, obs_value, steps = carry
            public_position = jnp.array(
                [jnp.argmax(obs_value[: env.size]), jnp.argmax(obs_value[env.size : 2 * env.size])]
            )
            return jnp.logical_and(
                jnp.any(public_position != rock_positions[target]), steps < 16
            )

        def navigate(carry):
            nav_key, state_value, obs_value, steps = carry
            nav_key, action_key = jax.random.split(nav_key)
            position = jnp.array(
                [jnp.argmax(obs_value[: env.size]), jnp.argmax(obs_value[env.size : 2 * env.size])]
            )
            destination = rock_positions[target]
            action = jnp.where(
                position[0] > destination[0],
                0,
                jnp.where(
                    position[0] < destination[0],
                    2,
                    jnp.where(position[1] < destination[1], 1, 3),
                ),
            )
            next_obs, next_state, _, done, _ = env.step(
                action_key, state_value, action, params
            )
            return nav_key, next_state, next_obs, steps + 1 + done.astype(jnp.int32) * 100

        nav_key = step_keys[-2]
        nav_key, state, obs, steps = jax.lax.while_loop(
            condition, navigate, (nav_key, state, obs, jnp.array(0, dtype=jnp.int32))
        )
        sample_key = step_keys[-1]
        _, _, reward, done, _ = env.step(sample_key, state, 4, params)
        valid = (
            (~unexpected_done)
            & (~done)
            & jnp.all(
                jnp.array(
                    [jnp.argmax(obs[: env.size]), jnp.argmax(obs[env.size : 2 * env.size])]
                )
                == rock_positions[target]
            )
            & (steps < 100)
        )
        return (
            jnp.stack(sensor_values),
            target,
            (reward > 0.0).astype(jnp.int8),
            steps,
            valid,
        )

    keys = jax.random.split(jax.random.PRNGKey(episode_seed & 0xFFFFFFFF), episodes)
    sensors, targets, outcomes, steps, valid = jax.jit(jax.vmap(one_episode))(keys)
    sensors_host = np.asarray(jax.device_get(sensors), dtype=np.int8)
    targets_host = np.asarray(jax.device_get(targets), dtype=np.int8)
    outcomes_host = np.asarray(jax.device_get(outcomes), dtype=np.int8)
    steps_host = np.asarray(jax.device_get(steps), dtype=np.int16)
    if not bool(np.asarray(jax.device_get(valid)).all()):
        raise RuntimeError("RockSample diagnostic probe violated its public contract")
    digest = sha256(b"TSASA-ROCKSAMPLE-PROBE-v1\0")
    for array in (sensors_host, targets_host, outcomes_host, steps_host):
        digest.update(array.tobytes())
    return RockProbeBatch(
        sensors_host,
        targets_host,
        outcomes_host,
        steps_host,
        digest.hexdigest(),
        map_digest,
    )


def _features(program: StateProgram, batch: RockProbeBatch) -> np.ndarray:
    if program.kind == "current":
        return np.zeros((len(batch),), dtype=np.int16)
    if program.kind == "last_nonzero_per_feature":
        return batch.sensors[:, -1].astype(np.int16)
    if program.kind == "bayes_rock":
        # Three repeated checks at one public distance have equal likelihood
        # ratios, so their signed sum is a sufficient log-odds coordinate.
        return batch.sensors.sum(axis=1).astype(np.int16)
    raise ValueError(program.kind)


def _fit_head(program: StateProgram, batch: RockProbeBatch) -> dict[int, float]:
    features = _features(program, batch)
    result = {}
    for feature in np.unique(features):
        mask = features == feature
        result[int(feature)] = (0.5 + float(batch.outcomes[mask].sum())) / (1.0 + int(mask.sum()))
    return result


def _predict(program: StateProgram, head: dict[int, float], batch: RockProbeBatch) -> np.ndarray:
    return np.fromiter(
        (head.get(int(value), 0.5) for value in _features(program, batch)),
        dtype=float,
        count=len(batch),
    )


def run_rocksample_verifier(
    *,
    seed: int,
    proposal_episodes: int = 8192,
    verification_episodes: int = 32768,
) -> dict[str, object]:
    programs = rocksample_programs()
    validate_prefix_code_lengths([item.code_length_bits for item in programs])
    map_seed = seed ^ 0x4D4150
    proposal = sample_rock_probe(
        episodes=proposal_episodes,
        map_seed=map_seed,
        episode_seed=seed ^ 0x50524F50,
    )
    verification = sample_rock_probe(
        episodes=verification_episodes,
        map_seed=map_seed,
        episode_seed=seed ^ 0x56455249,
    )
    baseline_program = next(item for item in programs if item.kind == "current")
    baseline_head = _fit_head(baseline_program, proposal)
    baseline_prediction = _predict(baseline_program, baseline_head, verification)
    baseline_loss = (baseline_prediction - verification.outcomes) ** 2
    rows = []
    certified = []
    for program in programs:
        if program.kind == "current":
            continue
        head = _fit_head(program, proposal)
        candidate_prediction = _predict(program, head, verification)
        gains = baseline_loss - (candidate_prediction - verification.outcomes) ** 2
        decision = triage_repair(
            gains,
            lower_bound=-1.0,
            upper_bound=1.0,
            delta=0.01,
            code_length_bits=program.code_length_bits,
            declared_probe_count=1,
            retain_tolerance=0.02,
            repair_tolerance=0.05,
            minimum_episodes=512,
        )
        rows.append(
            {
                "program": program.as_dict(),
                "decision": decision.as_dict(),
                "mean_brier_gain": float(np.mean(gains)),
                "brier_loss": float(np.mean((candidate_prediction - verification.outcomes) ** 2)),
            }
        )
        if decision.decision == "repair":
            certified.append(program)
    selected = min(
        certified,
        key=lambda item: (item.code_length_bits, item.carrier_dimension, item.name),
    ) if certified else None
    return {
        "schema": "tsasa-rocksample-verifier-v1",
        "pobax_task": "rocksample_5_5",
        "map_sha256": proposal.map_sha256,
        "map_agreement": proposal.map_sha256 == verification.map_sha256,
        "proposal_episodes": len(proposal),
        "verification_episodes": len(verification),
        "proposal_public_sha256": proposal.public_sha256,
        "verification_public_sha256": verification.public_sha256,
        "baseline_brier_loss": float(np.mean(baseline_loss)),
        "candidates": rows,
        "selected_program": None if selected is None else selected.as_dict(),
    }


def _rock_budget() -> PPOBudget:
    return PPOBudget(
        total_steps=500_000,
        num_envs=16,
        num_steps=128,
        num_minibatches=4,
        update_epochs=4,
        hidden_size=128,
        learning_rate=2.5e-3,
        gae_lambda=0.7,
        entropy_coefficient=0.2,
        action_concat=True,
    )


def run_rocksample_matrix(
    *, seeds: Sequence[int], status: str = "sealed-evaluation", progress: bool = True
) -> dict[str, object]:
    programs = list(rocksample_programs())
    programs.append(StateProgram(8, "oracle-public-full-state", "oracle", carrier_dimension=5))
    methods: list[tuple[str, StateProgram | None, bool]] = [
        ("current-observation-ppo", programs[0], False),
        ("ts-last-rock-observation-ppo", programs[1], False),
        ("bayesian-rock-log-odds-ppo", programs[2], False),
        ("oracle-public-full-state-ppo", programs[3], False),
        ("gru-ppo", None, True),
    ]
    budget = _rock_budget()
    rows = []
    for method, program, recurrent in methods:
        runs = []
        for seed in seeds:
            if progress:
                print(f"[{status}] rocksample {method} seed={seed}", flush=True)
            runs.append(
                run_ppo(
                    env_name="rocksample_5_5",
                    seed=int(seed),
                    budget=budget,
                    program=program,
                    recurrent=recurrent,
                )
            )
        returns = [float(run["evaluation"]["mean_return"]) for run in runs]
        rows.append(
            {
                "method": method,
                "program": None if program is None else program.as_dict(),
                "aggregate": {
                    "seeds": len(runs),
                    "mean_return": mean(returns),
                    "seed_standard_deviation_return": stdev(returns) if len(returns) > 1 else 0.0,
                    "network_parameter_count": runs[0]["network_parameter_count"],
                    "total_wall_seconds": sum(float(run["wall_seconds"]) for run in runs),
                },
                "runs": runs,
            }
        )
    unsigned = {
        "schema": "tsasa-rocksample-policy-matrix-v1",
        "status": status,
        "pobax_task": "rocksample_5_5",
        "seeds": list(seeds),
        "budget": budget.as_dict(),
        "methods": rows,
    }
    return {
        **unsigned,
        "result_sha256": object_sha256(unsigned, domain="TSASA-ROCKSAMPLE-POLICY-MATRIX-v1"),
        "scientific_sha256": object_sha256(
            scientific_projection(unsigned), domain="TSASA-ROCKSAMPLE-SCIENTIFIC-v1"
        ),
    }
