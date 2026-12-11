"""reward.py（規格）與 Rust 移植（joker_core.RewardCalculator）的差分測試：同一輸入序列 ⇒ 每步獎勵逐位元相同"""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

joker_core = pytest.importorskip("joker_core")

from joker_env.reward import RewardCalculator  # noqa: E402

settings.register_profile("rparity", max_examples=1500, deadline=None)
settings.load_profile("rparity")

info_strategy = st.fixed_dictionaries({
    "episode_step": st.integers(0, 2000),
    "chips": st.integers(0, 10**7),
    "blind_target": st.integers(-5, 10**7),
    "ante": st.integers(0, 10),
    "stage": st.integers(0, 4),
    "blind_type": st.integers(-1, 3),
    "plays_left": st.integers(-1, 8),
    "discards_left": st.integers(-1, 6),
    "money": st.integers(-30, 200),
    "score_delta": st.integers(-5, 10**7),
    "money_delta": st.integers(-30, 30),
    "last_action_type": st.integers(-1, 12),
    "last_action_cost": st.integers(0, 20),
    "joker_count": st.integers(0, 6),
    "joker_slot_limit": st.integers(1, 6),
    "game_end": st.integers(0, 2),
    "blind_cleared": st.booleans(),
    "cards_played": st.integers(0, 5),
    "cards_discarded": st.integers(0, 5),
    "hand_type": st.integers(-1, 12),
    "tag_id": st.integers(-1, 26),
    "consumable_id": st.integers(-1, 52),
    "joker_sold_id": st.integers(-1, 163),
    "best_shop_joker_cost": st.integers(0, 12),
    "flush_potential": st.floats(0, 1, width=32),
    "straight_potential": st.floats(0, 1, width=32),
    "pairs_potential": st.floats(0, 1, width=32),
    "joker_chip_contrib": st.floats(0, 1, width=32),
    "joker_mult_contrib": st.floats(0, 1, width=32),
    "joker_xmult_contrib": st.floats(0, 1, width=32),
    "score_efficiency": st.floats(0, 50, width=32),
    "boss_blind_id": st.integers(-1, 28),
    "shop_quality_score": st.floats(0, 1, width=32),
    "reroll_count_this_shop": st.integers(0, 8),
})


@given(st.lists(info_strategy, min_size=1, max_size=40))
def test_rust_reward_bit_identical_to_python(seq):
    py, rs = RewardCalculator(), joker_core.RewardCalculator()
    for i, info in enumerate(seq):
        a = py.calculate(dict(info))
        b = rs.calculate(dict(info))
        assert a == b, (i, info, a, b)
    assert py._build_tracker._total_hands == rs.build_total_hands


@pytest.mark.parametrize("seed", [3, 11, 99])
def test_step_fast_rewards_match_python_on_real_games(seed):
    from joker_env.fast_ppo import CoreBatchEnv

    n = 32
    rng = np.random.default_rng(seed)
    seeds = [int(x) for x in rng.integers(1, 1 << 62, size=n)]
    ref = CoreBatchEnv(n, seed=seed)          # Python 獎勵
    fast = joker_core.BatchEnv(n, seed=seed)  # Rust 獎勵（同 seed ⇒ 自動 reset 後的新局也相同）
    _, mask_r = ref.reset(seeds)
    _, mask_f, _, _ = fast.reset(seeds)
    for _ in range(300):
        at = np.array([rng.choice(np.flatnonzero(m[:13])) for m in mask_r], dtype=np.int64)
        aid = np.where(at == 0, rng.integers(1, 256, n), rng.integers(0, 2, n)).astype(np.int64)
        obs_r, mask_r, rew_r, term_r, trunc_r, _, _ = ref.step_raw(at, aid)
        obs_f, mask_f, rew_f, term_f, trunc_f, _, _ = fast.step_fast(at, aid)
        np.testing.assert_array_equal(rew_f, rew_r)
        np.testing.assert_array_equal(term_f, term_r)
        np.testing.assert_array_equal(trunc_f, trunc_r)
        np.testing.assert_array_equal(mask_f, mask_r)
