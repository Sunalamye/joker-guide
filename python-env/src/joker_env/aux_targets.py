"""Event-derived auxiliary targets, isolated from PPO's on-policy data.

The native event schema contains facts about a *completed policy decision*.
``obs`` and ``actions`` passed to :class:`BlindOutcomeBuffer` must describe the
state/action before that decision, not the autoreset observation returned by it.
Delayed labels are auxiliary-only and must be forwarded through the current
encoder.  No stored feature or autograd graph is reused across policy updates.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from joker_env.obs_schema import ACTION_TYPE_PLAY, ACTION_TYPE_PLAY_BEST

AUX_TARGET_SCHEMA_VERSION = 1
STAGE_BLIND = 1


def _event_columns(
    events: np.ndarray, fields: Sequence[str], required: Sequence[str]
) -> dict[str, np.ndarray]:
    events = np.asarray(events)
    if events.ndim != 2 or events.shape[1] != len(fields):
        raise ValueError("events must have shape [batch, len(EVENT_FIELDS)]")
    if events.dtype != np.int64:
        raise TypeError("events must be int64; IDs must not pass through floats")
    if len(set(fields)) != len(fields):
        raise ValueError("event field names must be unique")
    positions = {name: i for i, name in enumerate(fields)}
    missing = set(required) - positions.keys()
    if missing:
        raise ValueError(f"missing native event fields: {sorted(missing)}")
    return {name: events[:, positions[name]] for name in required}


def score_targets(
    events: np.ndarray, fields: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 symlog scores and a boolean validity mask.

    Schema v1 predicts one executed PLAY/PLAY_BEST hand.  Zero is a valid score;
    missing, saturated, or multi-hand aggregates are not supervised.  Conversion
    to float64 precedes symlog so large native int64 scores do not overflow FP16.
    The original events retain saturation/validity facts for reporting.
    """
    c = _event_columns(
        events,
        fields,
        ("score_delta", "score_valid", "score_saturated", "play_count", "action_type"),
    )
    valid = (
        (c["score_valid"] == 1)
        & (c["score_saturated"] == 0)
        & (c["play_count"] == 1)
        & np.isin(c["action_type"], (ACTION_TYPE_PLAY, ACTION_TYPE_PLAY_BEST))
    )
    score = c["score_delta"].astype(np.float64)
    target = (np.sign(score) * np.log1p(np.abs(score))).astype(np.float32)
    target[~valid] = 0.0
    return target, valid


def _masked_inputs(
    prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if prediction.shape != target.shape or prediction.shape != valid.shape:
        raise ValueError("prediction, target, and valid must have identical shapes")
    valid = valid.to(device=prediction.device, dtype=torch.bool)
    prediction = prediction.float()
    target = target.to(device=prediction.device, dtype=torch.float32)
    # 先遮掉再計算 loss，否則無效列的 NaN/Inf 乘 0 仍可能污染梯度。
    prediction = torch.where(valid, prediction, torch.zeros_like(prediction))
    target = torch.where(valid, target, torch.zeros_like(target))
    return prediction, target, valid.to(dtype=torch.float32)


def masked_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """Valid-sample-normalized Smooth L1, including an exact empty-batch zero."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    prediction, target, weight = _masked_inputs(prediction, target, valid)
    loss = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def masked_bce_loss(
    logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Valid-sample-normalized binary cross entropy on logits, in FP32."""
    logits, target, weight = _masked_inputs(logits, target, valid)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


@dataclass(frozen=True)
class _Sample:
    obs: np.ndarray
    actions: np.ndarray
    policy_version: int
    key: tuple[str, int, int, int]
    ante: int
    blind_type: int
    decision_index: int


@dataclass(frozen=True)
class _Resolved:
    sample: _Sample
    target: float


class BlindOutcomeBuffer:
    """Bounded CPU queue of delayed Blind outcomes; never a PPO replay buffer.

    Identity is ``(run namespace, env slot, episode sequence, blind instance)``.
    Ante/type is descriptive: vouchers can repeat an Ante inside one episode.
    ``max_age`` counts completed policy versions, from observation generation,
    and applies to both pending and resolved rows.  :meth:`sample` consumes FIFO
    rows without using any RNG and pads to a fixed shape with ``valid=False``.

    Only true Blind-phase states are added.  A matching clear resolves positive;
    true loss resolves the current Blind negative.  Truncation, unexplained
    boundaries, and restart censor rows rather than fabricate failures.
    """

    _REQUIRED = (
        "episode_sequence",
        "next_episode_sequence",
        "decision_index",
        "pre_ante",
        "pre_blind_type",
        "pre_stage",
        "pre_blind_instance",
        "action_type",
        "blind_cleared",
        "cleared_blind_instance",
        "blind_skipped",
        "terminated",
        "truncated",
        "win",
    )

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        max_pending: int = 65536,
        max_ready: int = 65536,
        max_age: int = 8,
        run_namespace: str | None = None,
    ):
        if obs_dim <= 0 or action_dim <= 0:
            raise ValueError("observation and action dimensions must be positive")
        if max_pending <= 0 or max_ready <= 0 or max_age < 0:
            raise ValueError("capacities must be positive and max_age nonnegative")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.max_pending = int(max_pending)
        self.max_ready = int(max_ready)
        self.max_age = int(max_age)
        self.run_namespace = self._namespace(run_namespace)
        self._pending: OrderedDict[int, _Sample] = OrderedDict()
        self._by_blind: dict[tuple[str, int, int, int], set[int]] = {}
        self._ready: deque[_Resolved] = deque()
        self._active: dict[int, tuple[str, int, int, int]] = {}
        self._last_seen: dict[int, tuple[int, int]] = {}
        self._next_id = 0
        self._policy_version: int | None = None
        self._counts: Counter[str] = Counter()
        self._discard_by_ante: Counter[str] = Counter()
        self._sample_age: Counter[str] = Counter()

    @staticmethod
    def _namespace(value: str | None) -> str:
        value = uuid4().hex if value is None else value
        if not isinstance(value, str) or not value:
            raise ValueError("run_namespace must be a nonempty string")
        return value

    def _discard(self, sample: _Sample, reason: str) -> None:
        self._counts[reason] += 1
        self._discard_by_ante[f"{reason}:ante_{sample.ante}"] += 1

    def _key(
        self, env_slot: int, episode: int, blind_instance: int
    ) -> tuple[str, int, int, int]:
        return (self.run_namespace, env_slot, episode, blind_instance)

    def _remove_pending(self, ident: int) -> _Sample:
        sample = self._pending.pop(ident)
        ids = self._by_blind[sample.key]
        ids.remove(ident)
        if not ids:
            del self._by_blind[sample.key]
        return sample

    def _cancel(self, key: tuple[str, int, int, int], reason: str) -> None:
        for ident in sorted(self._by_blind.get(key, ())):
            self._discard(self._remove_pending(ident), reason)
        if self._active.get(key[1]) == key:
            self._active.pop(key[1], None)

    def _resolve(self, key: tuple[str, int, int, int], target: float) -> None:
        for ident in sorted(self._by_blind.get(key, ())):
            sample = self._remove_pending(ident)
            self._ready.append(_Resolved(sample, target))
            self._counts["resolved_positive" if target else "resolved_negative"] += 1
            if len(self._ready) > self.max_ready:
                self._discard(self._ready.popleft().sample, "dropped_ready_capacity")
        if self._active.get(key[1]) == key:
            self._active.pop(key[1], None)

    def _advance(self, policy_version: int) -> None:
        if isinstance(policy_version, bool) or int(policy_version) != policy_version:
            raise ValueError("policy_version must be a nonnegative integer")
        policy_version = int(policy_version)
        if policy_version < 0 or (
            self._policy_version is not None and policy_version < self._policy_version
        ):
            raise ValueError("policy_version must not decrease")
        if policy_version == self._policy_version:
            return
        self._policy_version = policy_version
        # 加入順序的 policy_version 單調；舊 pending 只需掃至第一個仍有效者。
        while self._pending:
            ident, sample = next(iter(self._pending.items()))
            if policy_version - sample.policy_version <= self.max_age:
                break
            self._discard(self._remove_pending(ident), "expired_pending")
        # 完成 Blind 的順序不等於生成狀態順序，因此 ready 必須逐筆判齡。
        kept: deque[_Resolved] = deque()
        for ready in self._ready:
            if policy_version - ready.sample.policy_version > self.max_age:
                self._discard(ready.sample, "expired_ready")
            else:
                kept.append(ready)
        self._ready = kept

    def observe(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        events: np.ndarray,
        fields: Sequence[str],
        *,
        policy_version: int,
        env_offset: int = 0,
    ) -> None:
        """Add pre-decision rows and resolve outcomes from that same decision.

        ``env_offset`` disambiguates the two halves of a double-buffered rollout.
        Repeated/out-of-order decisions fail instead of silently double-counting.
        Arrays are copied for pending rows; reusing native output buffers is safe.
        """
        c = _event_columns(events, fields, self._REQUIRED)
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions)
        n = len(events)
        if obs.shape != (n, self.obs_dim) or actions.shape != (n, self.action_dim):
            raise ValueError("pre-decision observation/action batch has wrong shape")
        if not np.issubdtype(actions.dtype, np.integer):
            raise TypeError("actions must be integer-valued")
        if not np.isfinite(obs).all():
            raise ValueError("non-finite pre-decision observation")
        if env_offset < 0 or int(env_offset) != env_offset:
            raise ValueError("env_offset must be a nonnegative integer")
        if not np.array_equal(actions[:, 0], c["action_type"]):
            raise ValueError("actions do not match native event action_type")
        for flag in (
            "blind_cleared",
            "blind_skipped",
            "terminated",
            "truncated",
            "win",
        ):
            if not np.isin(c[flag], (0, 1)).all():
                raise ValueError(f"event {flag} is not boolean")
        if np.any(c["terminated"] & c["truncated"]):
            raise ValueError("terminated and truncated are mutually exclusive")
        if np.any(c["win"] & (1 - c["terminated"])):
            raise ValueError("win requires a true terminal event")
        if np.any((c["pre_stage"] == STAGE_BLIND) & (c["pre_blind_instance"] <= 0)):
            raise ValueError("Blind states need a positive blind_instance")
        if np.any(c["blind_cleared"] & (c["cleared_blind_instance"] <= 0)):
            raise ValueError("clear event needs its blind_instance")
        if np.any(c["episode_sequence"] < 0) or np.any(c["decision_index"] < 0):
            raise ValueError("episode and decision indices must be nonnegative")
        changed = c["next_episode_sequence"] != c["episode_sequence"]
        if np.any(
            changed & ~(c["terminated"].astype(bool) | c["truncated"].astype(bool))
        ):
            raise ValueError("autoreset without an ending event")
        if np.any(c["next_episode_sequence"] < c["episode_sequence"]):
            raise ValueError("episode sequence must not decrease")
        # 先核對整批的順序，避免 native buffer 誤重放造成部分重複入列。
        for i in range(n):
            seen = (int(c["episode_sequence"][i]), int(c["decision_index"][i]))
            if seen <= self._last_seen.get(env_offset + i, (-1, -1)):
                raise ValueError(
                    "repeated or out-of-order decision; reset namespace on restart"
                )
        self._advance(policy_version)
        for i in range(n):
            env_slot = int(env_offset + i)
            episode = int(c["episode_sequence"][i])
            decision = int(c["decision_index"][i])
            key = self._key(env_slot, episode, int(c["pre_blind_instance"][i]))
            old = self._active.get(env_slot)
            in_blind = c["pre_stage"][i] == STAGE_BLIND
            if old is not None and (old != key or not in_blind):
                self._cancel(old, "censored_boundary")
            self._last_seen[env_slot] = (episode, decision)
            self._counts["observed_rows"] += 1
            if in_blind:
                sample = _Sample(
                    obs[i].copy(),
                    actions[i].astype(np.int64, copy=True),
                    int(policy_version),
                    key,
                    int(c["pre_ante"][i]),
                    int(c["pre_blind_type"][i]),
                    decision,
                )
                ident = self._next_id
                self._next_id += 1
                self._pending[ident] = sample
                self._by_blind.setdefault(key, set()).add(ident)
                self._active[env_slot] = key
                self._counts["accepted_rows"] += 1
                if len(self._pending) > self.max_pending:
                    oldest = next(iter(self._pending))
                    self._discard(
                        self._remove_pending(oldest), "dropped_pending_capacity"
                    )
            if c["blind_cleared"][i]:
                cleared = self._key(
                    env_slot, episode, int(c["cleared_blind_instance"][i])
                )
                self._resolve(cleared, 1.0)
            if c["blind_skipped"][i]:
                self._cancel(key, "censored_skipped")
            if c["truncated"][i]:
                self._cancel(key, "censored_truncated")
            elif c["terminated"][i]:
                if not c["win"][i] and in_blind:
                    self._resolve(key, 0.0)
                else:
                    self._cancel(key, "censored_terminal_without_clear")

    def sample(self, batch_size: int, *, policy_version: int) -> dict[str, np.ndarray]:
        """Consume resolved auxiliary rows, padding to ``batch_size`` without RNG."""
        if batch_size <= 0 or int(batch_size) != batch_size:
            raise ValueError("batch_size must be a positive integer")
        batch_size = int(batch_size)
        self._advance(policy_version)
        result = {
            "obs": np.zeros((batch_size, self.obs_dim), dtype=np.float32),
            "actions": np.zeros((batch_size, self.action_dim), dtype=np.int64),
            "target": np.zeros(batch_size, dtype=np.float32),
            "valid": np.zeros(batch_size, dtype=np.bool_),
            "age": np.zeros(batch_size, dtype=np.int64),
            "policy_version": np.zeros(batch_size, dtype=np.int64),
        }
        for i in range(min(batch_size, len(self._ready))):
            ready = self._ready.popleft()
            sample = ready.sample
            age = int(policy_version) - sample.policy_version
            result["obs"][i] = sample.obs
            result["actions"][i] = sample.actions
            result["target"][i] = ready.target
            result["valid"][i] = True
            result["age"][i] = age
            result["policy_version"][i] = sample.policy_version
            self._sample_age[str(age)] += 1
            self._counts["sampled_rows"] += 1
        return result

    def reset_namespace(
        self, new_namespace: str | None = None, *, retain_ready: bool = True
    ) -> None:
        """Start fresh environments; unfinished old Blinds are always censored.

        Already-labelled rows may remain auxiliary data under the same age limit.
        Use a new buffer if policy version numbering itself restarts from zero.
        """
        new_namespace = self._namespace(new_namespace)
        if new_namespace == self.run_namespace:
            raise ValueError("restart must use a new run namespace")
        for sample in self._pending.values():
            self._discard(sample, "censored_restart")
        self._pending.clear()
        self._by_blind.clear()
        self._active.clear()
        self._last_seen.clear()
        if not retain_ready:
            for ready in self._ready:
                self._discard(ready.sample, "dropped_restart_ready")
            self._ready.clear()
        self.run_namespace = new_namespace

    def stats(self) -> dict[str, Any]:
        """JSON-compatible counters; censor/drop counts are numbers of state rows."""
        return {
            "schema_version": AUX_TARGET_SCHEMA_VERSION,
            "run_namespace": self.run_namespace,
            "pending": len(self._pending),
            "ready": len(self._ready),
            "max_pending": self.max_pending,
            "max_ready": self.max_ready,
            "max_age_policy_versions": self.max_age,
            "current_policy_version": self._policy_version,
            "counts": dict(self._counts),
            "discard_by_ante": dict(self._discard_by_ante),
            "sample_age_histogram": dict(self._sample_age),
        }
