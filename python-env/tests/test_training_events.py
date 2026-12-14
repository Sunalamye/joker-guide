"""Native training telemetry preserves trajectories and episode boundaries."""

import numpy as np
import pytest

joker_core = pytest.importorskip("joker_core")


def _step(env, at, aid, event, into):
    if not into:
        return env.step_fast(at, aid, events_out=event)
    n, w = env.n_envs, env.obs_width
    obs = np.empty((n, w), dtype=np.float32)
    mask = np.empty((n, joker_core.ACTION_MASK_SIZE), dtype=bool)
    reward = np.empty(n, dtype=np.float32)
    terminated = np.empty(n, dtype=bool)
    truncated = np.empty(n, dtype=bool)
    terminal_obs, finished = env.step_fast_into(
        at, aid, obs, mask, reward, terminated, truncated, events_out=event
    )
    return obs, mask, reward, terminated, truncated, terminal_obs, finished


@pytest.mark.parametrize("into", [False, True])
@pytest.mark.parametrize("auto_forced", [False, True])
def test_telemetry_preserves_complete_seeded_trajectory(into, auto_forced):
    assert joker_core.EVENT_SCHEMA_VERSION == 1
    fields = {name: i for i, name in enumerate(joker_core.EVENT_FIELDS)}
    envs = [joker_core.BatchEnv(4, seed=13, compact=True, auto_forced=auto_forced)
            for _ in range(2)]
    initial = [e.reset([7, 19, 31, 83]) for e in envs]
    for a, b in zip(*initial):
        np.testing.assert_array_equal(a, b)
    mask = initial[0][1]
    event = np.full((4, len(fields)), -123, dtype=np.int64)
    previous_sequence = np.ones(4, dtype=np.int64)
    previous_blind = np.zeros(4, dtype=np.int64)
    finished_count = 0
    for _ in range(200):
        priority = [17, 3, 4, 6, 14, 9] + list(range(19))
        at = np.array([next(t for t in priority if row[t]) for row in mask], dtype=np.int64)
        aid = np.where(at == 0, 1, 0).astype(np.int64)
        baseline = _step(envs[0], at, aid, None, into)
        tracked = _step(envs[1], at, aid, event, into)
        assert len(baseline) == len(tracked) == 7
        for a, b in zip(baseline, tracked):
            np.testing.assert_array_equal(a, b)
        column = lambda name: event[:, fields[name]]
        done = tracked[3] | tracked[4]
        np.testing.assert_array_equal(column("episode_sequence"), previous_sequence)
        np.testing.assert_array_equal(column("pre_blind_instance"), previous_blind)
        np.testing.assert_array_equal(column("next_episode_sequence"), previous_sequence + done)
        np.testing.assert_array_equal(column("terminated"), tracked[3])
        np.testing.assert_array_equal(column("truncated"), tracked[4])
        np.testing.assert_array_equal(column("action_type"), at)
        assert np.all(column("native_transitions") >= 1)
        assert np.all(column("native_transitions") <= (5 if auto_forced else 1))
        assert np.all(column("next_blind_instance")[done] == 0)
        assert np.all(column("score_valid")[~np.isin(at, [1, 17])] == 0)
        previous_sequence = column("next_episode_sequence").copy()
        previous_blind = column("next_blind_instance").copy()
        finished_count += int(done.sum())
        mask = baseline[1]
    assert finished_count > 0


def test_explicit_reset_advances_sequence_and_rejects_incomplete_seeds():
    env = joker_core.BatchEnv(2, seed=11, compact=True)
    at, aid = np.full(2, 3, dtype=np.int64), np.zeros(2, dtype=np.int64)
    events = np.zeros((2, len(joker_core.EVENT_FIELDS)), dtype=np.int64)
    seq = joker_core.EVENT_FIELDS.index("episode_sequence")
    env.reset([7, 7])
    env.step_fast(at, aid, events_out=events)
    assert events[:, seq].tolist() == [1, 1]
    env.reset([7, 7])
    env.step_fast(at, aid, events_out=events)
    assert events[:, seq].tolist() == [2, 2]
    with pytest.raises(ValueError, match="seed length mismatch"):
        env.reset([7])


@pytest.mark.parametrize("into", [False, True])
def test_event_buffer_shape_is_exact(into):
    env = joker_core.BatchEnv(2, compact=True)
    at, aid = np.full(2, 3, dtype=np.int64), np.zeros(2, dtype=np.int64)
    for shape in [(1, 2 * len(joker_core.EVENT_FIELDS)), (2, 1)]:
        with pytest.raises(ValueError, match="events_out must have shape"):
            _step(env, at, aid, np.empty(shape, dtype=np.int64), into)
