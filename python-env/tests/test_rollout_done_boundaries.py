"""Exercise the real double-buffer scheduler on CPU, including episode boundaries.

The scheduler and GAE functions are nested in ``train``.  Extract their actual
ASTs so this test executes production scheduling without allocating CUDA graphs
or duplicating that scheduling in a test-only implementation.
"""

import ast
import copy
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TRAINER = Path(__file__).resolve().parents[1] / "src/joker_env/fast_ppo.py"


def _nested_function(source, name):
    module = ast.parse(source)
    train = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "train"
    )
    return copy.deepcopy(
        next(
            node
            for node in train.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    )


def _bind_production_scheduler(source, namespace, obs, mask, next_done):
    # The three parameters supply the bindings declared nonlocal by production
    # rollout_double.  All other dependencies are CPU tensors or small test fakes.
    wrapper = ast.parse(
        "def bind(obs, mask, next_done):\n"
        "    def final_state():\n"
        "        return obs, mask, next_done\n"
        "    return rollout_double, final_state\n"
    ).body[0]
    wrapper.body.insert(0, _nested_function(source, "rollout_double"))
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(module, str(TRAINER), "exec"), namespace)
    return namespace["bind"](obs, mask, next_done)


class _ImmediatePool:
    """Preserve submit/result ordering without threads or accelerator work."""

    def submit(self, function, *args):
        result = function(*args)
        return SimpleNamespace(result=lambda: result)


class _ValueFromObservation:
    def value(self, obs):
        return obs[:, 0]


class _ScriptedHalf:
    def __init__(
        self, rows, observations, rewards, terminated, truncated, terminal_values
    ):
        self.rows = rows
        self.observations = observations
        self.rewards = rewards
        self.terminated = terminated
        self.truncated = truncated
        self.terminal_values = terminal_values
        self.steps = 0

    def step_packed(self, action_type, action_id):
        t = self.steps
        self.steps += 1
        rows = self.rows
        term = self.terminated[t, rows].copy()
        trunc = self.truncated[t, rows].copy()
        done = term | trunc
        terminal_obs = {
            int(i): np.array([self.terminal_values[t, rows][i]], dtype=np.float32)
            for i in np.flatnonzero(trunc)
        }
        finished = [
            {"env": int(i), "truncated": bool(trunc[i])} for i in np.flatnonzero(done)
        ]
        return (
            torch.from_numpy(self.observations[t + 1, rows].copy()),
            torch.ones((len(action_type), 1), dtype=torch.bool),
            self.rewards[t, rows].copy(),
            term,
            trunc,
            finished,
            terminal_obs,
        )


def _run_scheduler(source, pinned):
    n, t_steps = 4, 5
    terminated = np.zeros((t_steps, n), dtype=bool)
    truncated = np.zeros_like(terminated)
    # A terminates immediately, A later truncates, B has different boundaries,
    # and the final transition ends one A slot.  This catches a one-step shift
    # in either half and verifies the last_done value consumed by GAE.
    terminated[0, 0] = True
    truncated[1, 1] = True
    terminated[2, 2] = True
    truncated[3, 0] = True
    terminated[3, 3] = True
    terminated[4, 1] = True
    initial_done = np.array([0, 1, 0, 0], dtype=np.float32)
    observations = np.arange(1, (t_steps + 1) * n + 1, dtype=np.float32)
    observations = observations.reshape(t_steps + 1, n, 1)
    # Reset observations have conspicuously different values from old terminal
    # states; leaking their value into the preceding episode is easy to detect.
    for t, i in zip(*np.nonzero(terminated | truncated)):
        observations[t + 1, i, 0] += 1000
    rewards = np.arange(1, t_steps * n + 1, dtype=np.float32).reshape(t_steps, n) / 10
    terminal_values = -np.arange(1, t_steps * n + 1, dtype=np.float32).reshape(
        t_steps, n
    )
    model = _ValueFromObservation()
    half = n // 2
    envs = [
        _ScriptedHalf(
            slice(k * half, (k + 1) * half),
            observations,
            rewards,
            terminated,
            truncated,
            terminal_values,
        )
        for k in range(2)
    ]

    def policy_half(obs, mask):
        count = len(obs)
        return (
            torch.zeros((count, 1), dtype=torch.int64),
            torch.zeros(count),
            model.value(obs),
            torch.zeros((count, 2), dtype=torch.int64),
        )

    namespace = {
        "np": np,
        "torch": torch,
        "time": time,
        "N": n,
        "T": t_steps,
        "dev": torch.device("cpu"),
        "a": SimpleNamespace(gamma=0.9, gae_lambda=0.8),
        "model": model,
        "policy_half": policy_half,
        "to_device": lambda x, dev: torch.as_tensor(x, device=dev),
        "halves_state": [
            [
                torch.from_numpy(observations[0, k * half : (k + 1) * half].copy()),
                torch.ones((half, 1), dtype=torch.bool),
            ]
            for k in range(2)
        ],
        "env_halves": envs,
        "pool": _ImmediatePool(),
        "recent": deque(),
        "prof": {"infer": 0.0, "handle": 0.0},
        "rnorm": lambda reward, done: reward.copy(),
        "obs_b": torch.zeros((t_steps, n, 1)),
        "mask_b": torch.zeros((t_steps, n, 1), dtype=torch.bool),
        "done_b": torch.full((t_steps, n), -7.0),
        "act_b": torch.zeros((t_steps, n, 1), dtype=torch.int64),
        "logp_b": torch.zeros((t_steps, n)),
        "val_b": torch.zeros((t_steps, n)),
        "rew_b": torch.zeros((t_steps, n)),
        "pin_rew": torch.zeros((t_steps, n)) if pinned else None,
        "pin_done": torch.zeros((t_steps, n)) if pinned else None,
        "done_next_b": torch.zeros((t_steps, n)) if pinned else None,
        "event_history": None,
    }
    run, state = _bind_production_scheduler(
        source,
        namespace,
        torch.from_numpy(observations[0].copy()),
        torch.ones((n, 1), dtype=torch.bool),
        torch.from_numpy(initial_done.copy()),
    )
    run(t_steps)
    final_obs, _, final_done = state()
    done_after = terminated | truncated
    expected_done_before = np.vstack([initial_done, done_after[:-1].astype(np.float32)])
    np.testing.assert_array_equal(namespace["done_b"].numpy(), expected_done_before)
    np.testing.assert_array_equal(final_done.numpy(), done_after[-1].astype(np.float32))
    np.testing.assert_array_equal(namespace["obs_b"].numpy(), observations[:-1])
    np.testing.assert_array_equal(final_obs.numpy(), observations[-1])
    assert [env.steps for env in envs] == [t_steps, t_steps]
    assert len(namespace["recent"]) == int(done_after.sum())

    expected_rewards = rewards + 0.9 * terminal_values * truncated
    np.testing.assert_allclose(namespace["rew_b"].numpy(), expected_rewards, atol=1e-6)

    gae_module = ast.fix_missing_locations(
        ast.Module(
            body=[_nested_function(source, "gae")],
            type_ignores=[],
        )
    )
    exec(compile(gae_module, str(TRAINER), "exec"), namespace)
    actual_adv, actual_returns = namespace["gae"](final_obs, final_done)
    # Independent scalar GAE reference uses known transition endings, not the
    # production done buffer, so an incorrectly reset trajectory cannot pass.
    values = observations[:, :, 0]
    expected_adv = np.zeros((t_steps, n), dtype=np.float32)
    for i in range(n):
        carry = 0.0
        for t in reversed(range(t_steps)):
            continuing = float(not done_after[t, i])
            delta = (
                float(expected_rewards[t, i])
                + 0.9 * float(values[t + 1, i]) * continuing
                - float(values[t, i])
            )
            carry = delta + 0.9 * 0.8 * continuing * carry
            expected_adv[t, i] = carry
    np.testing.assert_allclose(actual_adv.numpy(), expected_adv, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(
        actual_returns.numpy(),
        expected_adv + values[:-1],
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.parametrize("pinned", [False, True])
def test_double_buffer_preserves_done_boundaries_and_gae(pinned):
    _run_scheduler(TRAINER.read_text(), pinned)
