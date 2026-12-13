"""引擎 0.6：PLAY_BEST 巨集動作在 Python 端的接線，以及消融用的 --disable-action-types"""
import numpy as np
import pytest

pytest.importorskip("joker_core")

from joker_env.fast_ppo import RustBatchEnv, actions_to_type_id  # noqa: E402
from joker_env.obs_schema import ACTION_TYPE_COUNT, ACTION_TYPE_DISCARD_BEST, ACTION_TYPE_PLAY_BEST, ACTION_TYPE_NAMES  # noqa: E402


def test_play_best_and_discard_best_indices():
    assert ACTION_TYPE_PLAY_BEST == 17
    assert ACTION_TYPE_DISCARD_BEST == ACTION_TYPE_COUNT - 1 == 18
    assert ACTION_TYPE_NAMES[ACTION_TYPE_PLAY_BEST] == "PLAY_BEST"
    assert ACTION_TYPE_NAMES[ACTION_TYPE_DISCARD_BEST] == "DISCARD_BEST"


def _run(env, steps=300, seed=0):
    rng = np.random.default_rng(seed)
    obs, mask = env.reset([int(x) for x in rng.integers(1, 1 << 60, size=env.n)])
    seen_legal = 0
    for _ in range(steps):
        m = np.asarray(mask)
        seen_legal += int(m[:, ACTION_TYPE_PLAY_BEST].sum())
        at = np.array([rng.choice(np.flatnonzero(r[:ACTION_TYPE_COUNT])) for r in m], dtype=np.int64)
        aid = np.where(at == 0, rng.integers(1, 256, env.n), 0).astype(np.int64)
        obs, mask, *_ = env.step_packed(at, aid)
    return seen_legal


def test_play_best_shows_up_in_the_mask_and_can_be_disabled():
    assert _run(RustBatchEnv(16, seed=1)) > 0
    assert _run(RustBatchEnv(16, seed=1, disable_types=[ACTION_TYPE_PLAY_BEST])) == 0


def test_disable_types_also_applies_with_zero_copy():
    env = RustBatchEnv(8, seed=2, zero_copy=True, disable_types=[ACTION_TYPE_PLAY_BEST])
    assert _run(env, steps=200) == 0


def test_actions_to_type_id_keeps_play_best_without_a_parameter():
    from joker_env.obs_layout import ACTION_PARAM_SIZES

    a = np.zeros((1, len(ACTION_PARAM_SIZES)), dtype=np.int64)
    a[0, 0] = ACTION_TYPE_PLAY_BEST
    at, aid = actions_to_type_id(a)
    assert (int(at[0]), int(aid[0])) == (ACTION_TYPE_PLAY_BEST, 0)
