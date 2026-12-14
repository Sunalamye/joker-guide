"""Event targets: zero scores, censored outcomes, identity, age, and gradients."""

import numpy as np
import pytest
import torch

from joker_env.aux_targets import (
    BlindOutcomeBuffer,
    masked_bce_loss,
    masked_huber_loss,
    score_targets,
)

FIELDS = (
    "episode_sequence",
    "next_episode_sequence",
    "decision_index",
    "pre_ante",
    "pre_blind_type",
    "pre_stage",
    "post_ante",
    "post_blind_type",
    "post_stage",
    "action_type",
    "action_id",
    "score_delta",
    "score_valid",
    "play_count",
    "blind_cleared",
    "blind_skipped",
    "terminated",
    "truncated",
    "win",
    "native_transitions",
    "cleared_ante",
    "cleared_blind_type",
    "skipped_ante",
    "skipped_blind_type",
    "next_ante",
    "next_blind_type",
    "next_stage",
    "pre_episode_step",
    "post_episode_step",
    "score_saturated",
    "pre_blind_instance",
    "post_blind_instance",
    "next_blind_instance",
    "cleared_blind_instance",
)


def event(**overrides):
    values = dict.fromkeys(FIELDS, 0)
    values.update(
        pre_ante=1,
        pre_stage=1,
        pre_blind_type=0,
        action_type=17,
        native_transitions=1,
        pre_blind_instance=1,
        post_blind_instance=1,
        next_blind_instance=1,
        cleared_blind_instance=-1,
        cleared_ante=-1,
        cleared_blind_type=-1,
    )
    values.update(overrides)
    return np.array([values[name] for name in FIELDS], dtype=np.int64)


def add(buf, rows, *, observations=None, policy_version=0, env_offset=0):
    rows = np.atleast_2d(rows)
    obs = (
        np.zeros((len(rows), 2), dtype=np.float32)
        if observations is None
        else np.asarray(observations, dtype=np.float32).reshape(len(rows), 2)
    )
    actions = np.zeros((len(rows), 2), dtype=np.int64)
    actions[:, 0] = rows[:, FIELDS.index("action_type")]
    buf.observe(
        obs, actions, rows, FIELDS, policy_version=policy_version, env_offset=env_offset
    )


def buffer(**kwargs):
    return BlindOutcomeBuffer(2, 2, run_namespace="test", **kwargs)


def test_score_zero_play_and_macro_are_valid_without_reward_proxy():
    rows = np.stack(
        [
            event(action_type=1, score_valid=1, play_count=1, score_delta=0),
            event(action_type=17, score_valid=1, play_count=1, score_delta=12345),
            event(action_type=2, score_valid=1, play_count=1, score_delta=100),
            event(action_type=17, score_valid=0, play_count=1, score_delta=999),
        ]
    )
    target, valid = score_targets(rows, FIELDS)
    assert valid.tolist() == [True, True, False, False]
    assert target.dtype == np.float32
    np.testing.assert_allclose(target, [0.0, np.log1p(12345), 0.0, 0.0], rtol=1e-6)
    pred = torch.tensor([1.0, 0.0, 3.0, 4.0], requires_grad=True)
    masked_huber_loss(
        pred, torch.from_numpy(target), torch.from_numpy(valid)
    ).backward()
    assert pred.grad[0] > 0  # 合法零分必須有學習訊號。
    assert torch.equal(pred.grad[2:], torch.zeros(2))


def test_score_saturation_and_multiple_plays_are_not_single_hand_targets():
    rows = np.stack(
        [
            event(score_valid=1, play_count=1, score_delta=np.iinfo(np.int64).max),
            event(
                score_valid=1,
                play_count=1,
                score_delta=np.iinfo(np.int64).max,
                score_saturated=1,
            ),
            event(score_valid=1, play_count=2, score_delta=100),
        ]
    )
    target, valid = score_targets(rows, FIELDS)
    assert valid.tolist() == [True, False, False]
    assert np.isfinite(target).all() and target[0] > 40
    assert target[1:].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("loss_fn", [masked_huber_loss, masked_bce_loss])
def test_masked_losses_ignore_nonfinite_padding_and_empty_batch(loss_fn):
    pred = torch.tensor([0.2, float("nan"), float("inf")], requires_grad=True)
    target = torch.tensor([1.0, float("inf"), float("nan")])
    valid = torch.tensor([True, False, False])
    got = loss_fn(pred, target, valid)
    expected = loss_fn(pred[:1], target[:1], valid[:1])
    torch.testing.assert_close(got, expected)
    got.backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad[1:], torch.zeros(2))
    empty_pred = torch.tensor([float("nan"), float("inf")], requires_grad=True)
    empty_loss = loss_fn(
        empty_pred, torch.full((2,), float("nan")), torch.zeros(2, dtype=torch.bool)
    )
    assert empty_loss.item() == 0.0
    empty_loss.backward()
    assert torch.equal(empty_pred.grad, torch.zeros(2))


def test_losses_normalize_by_valid_rows_and_reject_accidental_broadcast():
    p = torch.tensor([0.0, 7.0, 0.0])
    y = torch.tensor([1.0, 0.0, 1.0])
    mask = torch.tensor([True, False, True])
    torch.testing.assert_close(
        masked_bce_loss(p, y, mask), torch.log(torch.tensor(2.0))
    )
    torch.testing.assert_close(masked_huber_loss(p, y, mask), torch.tensor(0.5))
    with pytest.raises(ValueError, match="identical shapes"):
        masked_huber_loss(p[:, None], y, mask)


def test_auxiliary_loss_backpropagates_into_shared_features():
    trunk = torch.nn.Linear(2, 3, bias=False)
    head = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        trunk.weight.fill_(0.2)
        head.weight.fill_(0.3)
    features = trunk(torch.tensor([[1.0, 2.0], [3.0, 1.0]]))
    logits = head(features).squeeze(-1)
    loss = masked_bce_loss(logits, torch.zeros(2), torch.ones(2, dtype=torch.bool))
    loss.backward()
    assert trunk.weight.grad is not None and trunk.weight.grad.abs().sum() > 0
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_delayed_clear_resolves_predecision_rows_across_rollouts():
    buf = buffer(max_age=2)
    add(buf, event(decision_index=0), observations=[[10, 11]], policy_version=0)
    assert not buf.sample(2, policy_version=0)["valid"].any()
    add(
        buf,
        event(decision_index=1, blind_cleared=1, cleared_blind_instance=1),
        observations=[[20, 21]],
        policy_version=1,
    )
    batch = buf.sample(4, policy_version=1)
    np.testing.assert_array_equal(batch["obs"][:2], [[10, 11], [20, 21]])
    assert batch["target"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert batch["valid"].tolist() == [True, True, False, False]
    assert batch["age"].tolist() == [1, 0, 0, 0]
    assert not buf.sample(1, policy_version=1)["valid"].any()


def test_blind_loss_is_negative_and_truncation_is_censored():
    buf = buffer()
    rows = np.stack(
        [
            event(terminated=1, next_episode_sequence=1),
            event(truncated=1, next_episode_sequence=1),
        ]
    )
    add(buf, rows, observations=[[1, 1], [2, 2]])
    batch = buf.sample(4, policy_version=0)
    assert batch["valid"].sum() == 1
    assert batch["target"][0] == 0.0
    assert batch["obs"][0, 0] == 1.0
    assert buf.stats()["counts"]["censored_truncated"] == 1


def test_clear_at_time_limit_retains_known_positive_outcome():
    buf = buffer()
    add(
        buf,
        event(
            blind_cleared=1,
            cleared_blind_instance=1,
            truncated=1,
            next_episode_sequence=1,
        ),
    )
    batch = buf.sample(2, policy_version=0)
    assert batch["valid"].tolist() == [True, False]
    assert batch["target"][0] == 1.0


@pytest.mark.parametrize("ante", [8, 12, 38])
def test_final_ante_and_endless_do_not_infer_outcome_from_ante(ante):
    buf = buffer()
    rows = np.stack(
        [
            event(
                pre_ante=ante,
                blind_cleared=1,
                cleared_blind_instance=1,
                terminated=1,
                win=1,
                next_episode_sequence=1,
            ),
            event(pre_ante=ante, terminated=1, next_episode_sequence=1),
        ]
    )
    add(buf, rows)
    batch = buf.sample(3, policy_version=0)
    assert batch["valid"].tolist() == [True, True, False]
    assert batch["target"].tolist() == [1.0, 0.0, 0.0]


def test_terminal_win_without_clear_is_not_a_fabricated_label():
    buf = buffer()
    add(buf, event(terminated=1, win=1, next_episode_sequence=1))
    assert not buf.sample(1, policy_version=0)["valid"].any()
    assert buf.stats()["counts"]["censored_terminal_without_clear"] == 1


def test_episode_change_cannot_resolve_previous_episode():
    buf = buffer()
    add(buf, event(), observations=[[100, 100]])
    add(
        buf,
        event(
            episode_sequence=1,
            next_episode_sequence=1,
            blind_cleared=1,
            cleared_blind_instance=1,
        ),
        observations=[[200, 200]],
    )
    batch = buf.sample(3, policy_version=0)
    assert batch["valid"].sum() == 1
    assert batch["obs"][0, 0] == 200
    assert buf.stats()["counts"]["censored_boundary"] == 1


def test_repeated_ante_requires_distinct_blind_instance():
    buf = buffer()
    add(buf, event(pre_ante=3, pre_blind_instance=7), observations=[[7, 7]])
    add(
        buf,
        event(
            decision_index=1,
            pre_ante=3,
            pre_blind_instance=10,
            blind_cleared=1,
            cleared_blind_instance=10,
        ),
        observations=[[10, 10]],
    )
    batch = buf.sample(3, policy_version=0)
    assert batch["valid"].sum() == 1
    assert batch["obs"][0, 0] == 10
    assert buf.stats()["counts"]["censored_boundary"] == 1


def test_double_buffer_halves_are_independent_and_inputs_are_copied():
    buf = buffer()
    obs = np.array([[10.0, 11.0]], dtype=np.float32)
    actions = np.array([[17, 4]], dtype=np.int64)
    e = event()[None]
    buf.observe(obs, actions, e, FIELDS, policy_version=0, env_offset=0)
    obs[:] = 99
    actions[:] = 99
    add(buf, event(), observations=[[20, 21]], env_offset=1)
    add(
        buf,
        event(decision_index=1, blind_cleared=1, cleared_blind_instance=1),
        observations=[[12, 13]],
        env_offset=0,
    )
    add(
        buf,
        event(decision_index=1, terminated=1, next_episode_sequence=1),
        observations=[[22, 23]],
        env_offset=1,
    )
    batch = buf.sample(4, policy_version=0)
    np.testing.assert_array_equal(
        batch["obs"], [[10, 11], [12, 13], [20, 21], [22, 23]]
    )
    assert batch["actions"][0].tolist() == [17, 4]
    assert batch["target"].tolist() == [1, 1, 0, 0]


def test_pending_and_ready_age_use_generation_version():
    buf = buffer(max_age=1)
    add(buf, event(), observations=[[1, 1]], policy_version=0)
    add(
        buf,
        event(decision_index=1, blind_cleared=1, cleared_blind_instance=1),
        observations=[[2, 2]],
        policy_version=2,
    )
    batch = buf.sample(4, policy_version=2)
    assert batch["valid"].sum() == 1 and batch["obs"][0, 0] == 2
    assert buf.stats()["counts"]["expired_pending"] == 1
    add(
        buf,
        event(
            decision_index=2,
            pre_blind_instance=2,
            blind_cleared=1,
            cleared_blind_instance=2,
        ),
        policy_version=2,
    )
    assert not buf.sample(4, policy_version=4)["valid"].any()
    assert buf.stats()["counts"]["expired_ready"] == 1


def test_age_boundary_is_inclusive():
    buf = buffer(max_age=1)
    add(buf, event(), policy_version=0)
    add(
        buf,
        event(decision_index=1, blind_cleared=1, cleared_blind_instance=1),
        policy_version=1,
    )
    batch = buf.sample(2, policy_version=1)
    assert batch["valid"].all() and batch["age"].tolist() == [1, 0]


def test_bounded_capacity_reports_drops_without_turning_them_into_failures():
    buf = buffer(max_pending=2, max_ready=1)
    for index in range(3):
        add(
            buf,
            event(
                decision_index=index,
                blind_cleared=int(index == 2),
                cleared_blind_instance=1 if index == 2 else -1,
            ),
            observations=[[index, index]],
        )
    batch = buf.sample(3, policy_version=0)
    assert batch["valid"].sum() == 1 and batch["target"][0] == 1
    assert batch["obs"][0, 0] == 2
    stats = buf.stats()
    assert stats["counts"]["dropped_pending_capacity"] == 1
    assert stats["counts"]["dropped_ready_capacity"] == 1
    assert stats["pending"] == 0 and stats["ready"] == 0


def test_restart_censors_unfinished_but_can_keep_resolved_aux_data():
    buf = buffer()
    add(
        buf,
        np.stack([event(), event(blind_cleared=1, cleared_blind_instance=1)]),
        observations=[[10, 10], [20, 20]],
    )
    buf.reset_namespace("after-restart")
    assert buf.stats()["pending"] == 0 and buf.stats()["ready"] == 1
    assert buf.stats()["counts"]["censored_restart"] == 1
    add(buf, event(blind_cleared=1, cleared_blind_instance=1), observations=[[30, 30]])
    batch = buf.sample(3, policy_version=0)
    assert batch["valid"].sum() == 2
    assert batch["obs"][:2, 0].tolist() == [20, 30]
    with pytest.raises(ValueError, match="new run namespace"):
        buf.reset_namespace("after-restart")


def test_shop_and_skipped_blinds_do_not_create_battle_labels():
    buf = buffer()
    add(buf, np.stack([event(pre_stage=3), event(pre_stage=0, blind_skipped=1)]))
    assert not buf.sample(2, policy_version=0)["valid"].any()
    assert buf.stats()["pending"] == 0


def test_large_integer_episode_ids_remain_distinct():
    buf = buffer()
    episode = 2**53
    add(
        buf,
        event(episode_sequence=episode, next_episode_sequence=episode),
        observations=[[1, 1]],
    )
    add(
        buf,
        event(
            episode_sequence=episode + 1,
            next_episode_sequence=episode + 1,
            blind_cleared=1,
            cleared_blind_instance=1,
        ),
        observations=[[2, 2]],
    )
    batch = buf.sample(2, policy_version=0)
    assert batch["valid"].sum() == 1 and batch["obs"][0, 0] == 2


def test_bad_schema_duplicate_decisions_and_version_regression_fail_fast():
    buf = buffer()
    with pytest.raises(TypeError, match="int64"):
        score_targets(event()[None].astype(np.float64), FIELDS)
    with pytest.raises(ValueError, match="missing native"):
        score_targets(np.zeros((1, 1), dtype=np.int64), ["score_delta"])
    add(buf, event(), policy_version=2)
    with pytest.raises(ValueError, match="repeated or out-of-order"):
        add(buf, event(), policy_version=2)
    with pytest.raises(ValueError, match="must not decrease"):
        buf.sample(1, policy_version=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        add(buffer(), event(terminated=1, truncated=1))


def test_queue_does_not_consume_training_rng():
    np.random.seed(50)
    torch.manual_seed(50)
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    buf = buffer()
    add(buf, event(blind_cleared=1, cleared_blind_instance=1))
    buf.sample(4, policy_version=0)
    after = np.random.get_state()
    assert np_before[0] == after[0]
    np.testing.assert_array_equal(np_before[1], after[1])
    assert np_before[2:] == after[2:]
    assert torch.equal(torch_before, torch.get_rng_state())


@pytest.mark.parametrize("auto_forced", [False, True])
def test_native_stream_produces_finite_score_and_completed_blind_targets(auto_forced):
    core = pytest.importorskip("joker_core")
    env = core.BatchEnv(4, seed=13, compact=True, auto_forced=auto_forced)
    obs, mask = env.reset([7, 19, 31, 83])[:2]
    queue = BlindOutcomeBuffer(obs.shape[1], 23, max_age=100, run_namespace="native")
    events = np.zeros((4, len(core.EVENT_FIELDS)), dtype=np.int64)
    fields = {name: i for i, name in enumerate(core.EVENT_FIELDS)}
    score_count = positive = negative = 0
    priority = [17, 3, 4, 6, 14, 9] + list(range(19))
    for step in range(120):
        at = np.array(
            [next(t for t in priority if row[t]) for row in mask], dtype=np.int64
        )
        aid = np.where(at == 0, 1, 0).astype(np.int64)
        actions = np.zeros((4, 23), dtype=np.int64)
        actions[:, 0] = at
        pre_obs = obs.copy()
        obs, mask, _, _, _, _, _ = env.step_fast(at, aid, events_out=events)
        queue.observe(
            pre_obs, actions, events, core.EVENT_FIELDS, policy_version=step // 8
        )
        target, valid = score_targets(events, core.EVENT_FIELDS)
        raw = events[:, fields["score_delta"]]
        np.testing.assert_allclose(
            target[valid], np.log1p(raw[valid].astype(np.float64)), rtol=1e-6
        )
        score_count += int(valid.sum())
        batch = queue.sample(128, policy_version=step // 8)
        assert np.isfinite(batch["obs"]).all() and np.isfinite(batch["target"]).all()
        # 原始 observation 的 stage=Blind，不能混入clear後/重開局的觀測。
        np.testing.assert_allclose(batch["obs"][batch["valid"], 3], 0.25)
        labels = batch["target"][batch["valid"]]
        positive += int((labels == 1).sum())
        negative += int((labels == 0).sum())
    assert score_count > 0 and positive > 0 and negative > 0
