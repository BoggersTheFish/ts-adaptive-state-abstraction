"""POBAX adapters that vary state encoders while holding policy inputs fixed."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import spaces

from .programs import StateProgram


@struct.dataclass
class ProgramEnvState:
    env_state: Any
    history: jax.Array
    memory: jax.Array
    elapsed: jax.Array
    last_action: jax.Array


class ProgramObservationWrapper:
    """Append a fixed-width deterministic memory slot to public observations."""

    def __init__(self, env: Any, program: StateProgram, *, memory_width: int | None = None):
        self._env = env
        self._unwrapped = getattr(env, "_unwrapped", env)
        self.program = program
        shape = env.observation_space(env.default_params).shape
        if len(shape) != 1:
            raise ValueError("program wrapper currently supports vector observations only")
        self.obs_width = int(shape[0])
        if memory_width is None and program.kind == "frame_stack":
            memory_width = self.obs_width * program.lag
        self.memory_width = self.obs_width if memory_width is None else int(memory_width)
        if self.memory_width < self.obs_width:
            raise ValueError("memory_width may not truncate the public observation")
        self.history_length = max(1, program.lag + 1)
        cursor = env
        while hasattr(cursor, "_env"):
            cursor = cursor._env
        self.rock_count = int(getattr(cursor, "k", 0))
        self.rock_size = int(getattr(cursor, "size", 0))
        self.rock_positions = getattr(cursor, "rock_positions", None)
        self.rock_half_distance = float(getattr(cursor, "half_efficiency_distance", 1.0))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def observation_space(self, params: Any) -> spaces.Box:
        base = self._env.observation_space(params)
        low_scalar = float(np.min(np.asarray(base.low))) if np.ndim(base.low) else float(base.low)
        high_scalar = float(np.max(np.asarray(base.high))) if np.ndim(base.high) else float(base.high)
        return spaces.Box(
            low=min(-20.0, low_scalar),
            high=max(20.0, high_scalar),
            shape=(self.obs_width + self.memory_width,),
            dtype=jnp.float32,
        )

    def action_space(self, params: Any) -> Any:
        return self._env.action_space(params)

    def _pad(self, obs: jax.Array) -> jax.Array:
        return jnp.pad(obs.astype(jnp.float32), (0, self.memory_width - self.obs_width))

    def _initial_memory(self, obs: jax.Array) -> jax.Array:
        if self.program.kind == "persistent_initial":
            return self._pad(obs)
        if self.program.kind == "persistent_initial_flipped":
            flipped = obs.at[0].set(1.0 - obs[0])
            return self._pad(flipped)
        if self.program.kind == "bayes_rock":
            return jnp.zeros((self.memory_width,), dtype=jnp.float32)
        if self.program.kind == "elapsed_clock":
            return jnp.zeros((self.memory_width,), dtype=jnp.float32)
        return jnp.zeros((self.memory_width,), dtype=jnp.float32)

    def _initial_history(self, obs: jax.Array) -> jax.Array:
        history = jnp.zeros((self.history_length, self.obs_width), dtype=jnp.float32)
        return history.at[0].set(obs.astype(jnp.float32))

    def _encoded_memory(
        self,
        obs: jax.Array,
        history: jax.Array,
        memory: jax.Array,
        elapsed: jax.Array,
    ) -> jax.Array:
        if self.program.kind == "current":
            return jnp.zeros((self.memory_width,), dtype=jnp.float32)
        if self.program.kind == "lag":
            return self._pad(history[self.program.lag])
        if self.program.kind == "frame_stack":
            return history[1 : self.program.lag + 1].reshape(-1)
        if self.program.kind == "elapsed_clock":
            return jnp.zeros((self.memory_width,), dtype=jnp.float32).at[0].set(
                elapsed.astype(jnp.float32)
            )
        return memory

    def _output(self, obs: jax.Array, state: ProgramEnvState) -> jax.Array:
        return jnp.concatenate(
            [
                obs.astype(jnp.float32),
                self._encoded_memory(obs, state.history, state.memory, state.elapsed),
            ]
        )

    @partial(jax.jit, static_argnums=(0, -1))
    def reset(self, key: chex.PRNGKey, params: Any = None):
        obs, env_state = self._env.reset(key, params)
        state = ProgramEnvState(
            env_state=env_state,
            history=self._initial_history(obs),
            memory=self._initial_memory(obs),
            elapsed=jnp.array(0, dtype=jnp.int32),
            last_action=jnp.array(-1, dtype=jnp.int32),
        )
        return self._output(obs, state), state

    def _updated_memory(
        self,
        obs: jax.Array,
        old: ProgramEnvState,
        action: jax.Array,
    ) -> jax.Array:
        if self.program.kind == "last_nonzero_per_feature":
            rock_obs = obs[-self.rock_count :]
            old_rocks = old.memory[-self.rock_count :]
            new_rocks = jnp.where(rock_obs != 0.0, rock_obs, old_rocks)
            if self.rock_positions is not None:
                position = jnp.array(
                    [jnp.argmax(obs[: self.rock_size]), jnp.argmax(obs[self.rock_size : 2 * self.rock_size])]
                )
                sampled = jnp.all(self.rock_positions == position, axis=1)
                new_rocks = jnp.where((action == 4) & sampled, -1.0, new_rocks)
            return jnp.zeros((self.memory_width,), dtype=jnp.float32).at[
                -self.rock_count :
            ].set(new_rocks)
        if self.program.kind == "bayes_rock":
            rock_obs = obs[-self.rock_count :]
            old_odds = old.memory[-self.rock_count :]
            position = jnp.array(
                [jnp.argmax(obs[: self.rock_size]), jnp.argmax(obs[self.rock_size : 2 * self.rock_size])]
            )
            checked_index = jnp.clip(action - 5, 0, self.rock_count - 1)
            distance = jnp.linalg.norm(position - self.rock_positions[checked_index])
            reliability = 0.5 * (1.0 + 2.0 ** (-distance / self.rock_half_distance))
            weight = jnp.log(reliability / (1.0 - reliability))
            signed_evidence = rock_obs[checked_index] * weight
            checked_odds = old_odds.at[checked_index].add(
                jnp.where(action > 4, signed_evidence, 0.0)
            )
            sampled = jnp.all(self.rock_positions == position, axis=1)
            checked_odds = jnp.where((action == 4) & sampled, -8.0, checked_odds)
            checked_odds = jnp.clip(checked_odds, -8.0, 8.0)
            return jnp.zeros((self.memory_width,), dtype=jnp.float32).at[
                -self.rock_count :
            ].set(checked_odds)
        del action
        return old.memory

    @partial(jax.jit, static_argnums=(0, -1))
    def step(self, key: chex.PRNGKey, state: ProgramEnvState, action: jax.Array, params: Any = None):
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, params
        )
        shifted = jnp.concatenate(
            [obs.astype(jnp.float32)[None, :], state.history[:-1]], axis=0
        )
        updated_memory = self._updated_memory(obs, state, action)
        next_state = ProgramEnvState(
            env_state=env_state,
            history=jnp.where(done, self._initial_history(obs), shifted),
            memory=jnp.where(done, self._initial_memory(obs), updated_memory),
            elapsed=jnp.where(done, 0, state.elapsed + 1),
            last_action=jnp.where(done, -1, action).astype(jnp.int32),
        )
        return self._output(obs, next_state), next_state, reward, done, info


def _raw_pobax_env(env_name: str, rand_key: jax.Array, *, oracle: bool = False):
    from pobax.definitions import ROOT_DIR
    from pobax.envs.jax.rocksample import FullyObservableWrapper, RockSample
    from pobax.envs.jax.simple_chain import FullyObservableSimpleChain, SimpleChain
    from pobax.envs.jax.tmaze import TMaze

    if env_name.startswith("tmaze_"):
        hallway_length = int(env_name.split("_")[-1])
        env = TMaze(hallway_length=hallway_length, perfect_memory=oracle)
    elif env_name == "simple_chain":
        env = FullyObservableSimpleChain(n=10) if oracle else SimpleChain(n=10)
    elif env_name.startswith("rocksample"):
        suffix = env_name.split("rocksample", 1)[1]
        config_name = f"rocksample{suffix}_config.json" if suffix else "rocksample_7_8_config.json"
        config_path = Path(ROOT_DIR, "envs", "configs", config_name)
        env = RockSample(rand_key, config_path=config_path)
        if oracle:
            env = FullyObservableWrapper(env)
    else:
        raise ValueError(f"unsupported TSASA POBAX environment: {env_name}")
    return env, env.default_params


def build_program_env(
    env_name: str,
    rand_key: jax.Array,
    program: StateProgram,
    *,
    gamma: float = 0.99,
    action_concat: bool = False,
):
    """Build a POBAX-compatible vector environment for a state program."""
    from pobax.envs.wrappers.gymnax import (
        ActionConcatWrapper,
        LogWrapper,
        TimeLimitWrapper,
        VecEnv,
    )
    from pobax.envs.wrappers.observation import NamedObservationWrapper

    raw, params = _raw_pobax_env(env_name, rand_key, oracle=program.kind == "oracle")
    env = ProgramObservationWrapper(raw, program)
    if action_concat:
        env = ActionConcatWrapper(env)
    env = TimeLimitWrapper(env)
    env = LogWrapper(env, gamma=gamma)
    env = NamedObservationWrapper(env)
    env = VecEnv(env)
    return env, params
