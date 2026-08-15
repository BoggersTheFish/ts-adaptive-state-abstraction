"""Thin reproducible runner around the pinned POBAX PPO implementation."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tsasa-matplotlib")

import jax
import numpy as np

from .programs import StateProgram


@dataclass(frozen=True)
class PPOBudget:
    total_steps: int = 1_000_000
    num_envs: int = 32
    num_steps: int = 64
    num_minibatches: int = 4
    update_epochs: int = 4
    hidden_size: int = 32
    learning_rate: float = 2.5e-4
    gae_lambda: float = 0.7
    gamma: float = 0.99
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    action_concat: bool = True

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _args(env_name: str, budget: PPOBudget, *, recurrent: bool):
    from pobax.config import PPOHyperparams

    args = PPOHyperparams()
    args.env = env_name
    args.num_envs = budget.num_envs
    args.num_steps = budget.num_steps
    args.num_minibatches = budget.num_minibatches
    args.update_epochs = budget.update_epochs
    args.total_steps = budget.total_steps
    args.hidden_size = budget.hidden_size
    args.memoryless = not recurrent
    args.perfect_memory = False
    args.action_concat = budget.action_concat
    args.gamma = budget.gamma
    args.steps_log_freq = 1
    args.update_log_freq = 1
    args.anneal_lr = True
    args.double_critic = False
    args.image_size = 32
    args.clip_eps = 0.2
    args.max_grad_norm = 0.5
    args.debug = False
    return args


def _hparams(budget: PPOBudget) -> dict[str, jax.Array]:
    return {
        "lr": jax.numpy.array(budget.learning_rate),
        "ld_weight": jax.numpy.array(0.0),
        "vf_coeff": jax.numpy.array(budget.value_coefficient),
        "lambda0": jax.numpy.array(budget.gae_lambda),
        "lambda1": jax.numpy.array(0.5),
        "entropy_coeff": jax.numpy.array(budget.entropy_coefficient),
    }


def _metric_summary(info: dict[str, Any]) -> dict[str, float | int]:
    host = jax.device_get(info)
    mask = np.asarray(host["returned_episode"], dtype=bool)
    returns = np.asarray(host["returned_episode_returns"], dtype=float)[mask]
    lengths = np.asarray(host["returned_episode_lengths"], dtype=float)[mask]
    if returns.size == 0:
        raise RuntimeError("POBAX evaluation produced no completed episodes")
    return {
        "episodes": int(returns.size),
        "mean_return": float(np.mean(returns)),
        "return_standard_error": float(np.std(returns, ddof=1) / np.sqrt(returns.size))
        if returns.size > 1
        else 0.0,
        "success_rate": float(np.mean(returns > 3.9)),
        "mean_episode_length": float(np.mean(lengths)),
    }


def run_ppo(
    *,
    env_name: str,
    seed: int,
    budget: PPOBudget,
    program: StateProgram | None,
    recurrent: bool = False,
) -> dict[str, object]:
    """Train once; explicit programs share a padded observation and MLP head."""
    if recurrent and program is not None:
        raise ValueError("the GRU baseline consumes the native public observation")
    from pobax.algos import ppo as pobax_ppo
    from pobax.envs import get_env as original_get_env

    args = _args(env_name, budget, recurrent=recurrent)
    make_key = jax.random.PRNGKey((seed ^ 0x50504F4D) & 0xFFFFFFFF)
    train_key = jax.random.PRNGKey(seed & 0xFFFFFFFF)

    if program is not None:
        from .pobax_envs import build_program_env

        def selected_get_env(
            requested_env: str,
            rand_key: jax.Array,
            **kwargs: Any,
        ):
            del kwargs
            return build_program_env(
                requested_env,
                rand_key,
                program,
                gamma=budget.gamma,
                action_concat=budget.action_concat,
            )

        pobax_ppo.get_env = selected_get_env
    else:
        pobax_ppo.get_env = original_get_env

    try:
        train = pobax_ppo.make_train(args, make_key)
        compiled = jax.jit(train)
        started = perf_counter()
        output = compiled(_hparams(budget), train_key)
        jax.block_until_ready(output["final_eval_metric"]["returned_episode_returns"])
        wall_seconds = perf_counter() - started
    finally:
        pobax_ppo.get_env = original_get_env

    summary = _metric_summary(output["final_eval_metric"])
    parameter_count = int(
        sum(np.asarray(leaf).size for leaf in jax.tree.leaves(output["runner_state"][0].params))
    )
    return {
        "schema": "tsasa-ppo-run-v1",
        "env": env_name,
        "seed": seed,
        "representation": "gru-native-history" if recurrent else program.name,
        "program": None if program is None else program.as_dict(),
        "recurrent": recurrent,
        "budget": budget.as_dict(),
        "network_parameter_count": parameter_count,
        "wall_seconds": wall_seconds,
        "evaluation": summary,
    }
