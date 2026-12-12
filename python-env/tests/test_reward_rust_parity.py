"""reward.py（規格）與 Rust 移植（joker_core.RewardCalculator）的差分測試：同一輸入序列 ⇒ 每步獎勵逐位元相同"""
import numpy as np

from joker_env.obs_schema import ACTION_TYPE_COUNT  # noqa: E402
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
    "last_action_type": st.integers(-1, 16),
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
    "shop_item_bought": st.integers(-1, 3),
    "joker_bought_id": st.one_of(st.just(-1), st.integers(0, 159)),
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
        at = np.array([rng.choice(np.flatnonzero(m[:ACTION_TYPE_COUNT])) for m in mask_r], dtype=np.int64)
        aid = np.where(at == 0, rng.integers(1, 256, n), rng.integers(0, 2, n)).astype(np.int64)
        obs_r, mask_r, rew_r, term_r, trunc_r, _, _ = ref.step_raw(at, aid)
        obs_f, mask_f, rew_f, term_f, trunc_f, _, _ = fast.step_fast(at, aid)
        np.testing.assert_array_equal(rew_f, rew_r)
        np.testing.assert_array_equal(term_f, term_r)
        np.testing.assert_array_equal(trunc_f, trunc_r)
        np.testing.assert_array_equal(mask_f, mask_r)


# ============================================================================
# #23 獎勵設定檔：Python 與 Rust 讀同一份 JSON ⇒ 每步獎勵仍逐位元相同
# ============================================================================
import glob  # noqa: E402
import pathlib  # noqa: E402

from joker_env.reward import RewardConfig  # noqa: E402

_CONFIG_DIR = pathlib.Path(__file__).resolve().parents[2] / "configs" / "reward"
_CONFIGS = sorted(glob.glob(str(_CONFIG_DIR / "*.json")))


def test_shipped_configs_exist():
    names = {pathlib.Path(p).stem for p in _CONFIGS}
    assert {"default", "e4_cap2", "minimal", "shop_fix", "pbrs"} <= names


def test_default_json_equals_builtin_defaults():
    assert RewardConfig.from_json(pathlib.Path(_CONFIG_DIR / "default.json").read_text()) == RewardConfig()


@pytest.mark.parametrize("path", _CONFIGS, ids=lambda p: pathlib.Path(p).stem)
@settings(max_examples=300, deadline=None)
@given(seq=st.lists(info_strategy, min_size=1, max_size=40))
def test_rust_reward_bit_identical_to_python_under_config(path, seq):
    text = pathlib.Path(path).read_text()
    py, rs = RewardCalculator(RewardConfig.from_json(text)), joker_core.RewardCalculator(text)
    for i, info in enumerate(seq):
        a = py.calculate(dict(info))
        b = rs.calculate(dict(info))
        assert a == b, (i, info, a, b)


@given(seq=st.lists(info_strategy, min_size=1, max_size=40))
@settings(max_examples=200, deadline=None)
def test_default_config_file_is_bit_identical_to_no_config(seq):
    text = (_CONFIG_DIR / "default.json").read_text()
    a_py, b_py = RewardCalculator(RewardConfig()), RewardCalculator(RewardConfig.from_json(text))
    a_rs, b_rs = joker_core.RewardCalculator(), joker_core.RewardCalculator(text)
    for info in seq:
        x = a_py.calculate(dict(info))
        assert x == b_py.calculate(dict(info)) == a_rs.calculate(dict(info)) == b_rs.calculate(dict(info))


def test_e4_and_minimal_change_what_they_should():
    e4 = RewardConfig.from_json((_CONFIG_DIR / "e4_cap2.json").read_text())
    mn = RewardConfig.from_json((_CONFIG_DIR / "minimal.json").read_text())
    from joker_env.reward import game_end_reward

    assert game_end_reward(1, 8, e4) == 2.0 and game_end_reward(1, 8) == 5.0
    assert game_end_reward(2, 1, e4) == game_end_reward(2, 1) == -2.0 + 1.5 / 8
    assert mn.play == mn.discard == mn.shop == mn.cash_out == 0.0 and mn.blind_clear == mn.ante_progress == 1.0


@pytest.mark.parametrize("bad", ['{"win_rewrd": 2.0}', '{"scale": {"plya": 0.0}}', '[1, 2]'])
def test_unknown_keys_are_rejected_on_both_sides(bad):
    with pytest.raises(ValueError):
        RewardConfig.from_json(bad)
    with pytest.raises(ValueError):
        joker_core.RewardCalculator(bad)
    with pytest.raises(ValueError):
        joker_core.BatchEnv(2, seed=1, reward_config=bad)


@pytest.mark.parametrize("name", ["e4_cap2", "minimal", "shop_fix", "pbrs"])
def test_step_fast_rewards_match_python_on_real_games_under_config(name, monkeypatch):
    """真實對局（含 episode 自動 reset）：Rust BatchEnv 的獎勵設定在新局之間保留，且與 Python 獎勵逐位元相同"""
    from joker_env.fast_ppo import CoreBatchEnv

    path = _CONFIG_DIR / f"{name}.json"
    monkeypatch.setenv("JOKER_REWARD_CONFIG", str(path))  # CoreBatchEnv 的 Python RewardCalculator 由此讀取
    n, seed = 32, 5
    rng = np.random.default_rng(seed)
    seeds = [int(x) for x in rng.integers(1, 1 << 62, size=n)]
    ref = CoreBatchEnv(n, seed=seed)
    fast = joker_core.BatchEnv(n, seed=seed, reward_config=path.read_text())
    _, mask_r = ref.reset(seeds)
    fast.reset(seeds)
    n_done = 0
    for _ in range(400):
        at = np.array([rng.choice(np.flatnonzero(m[:ACTION_TYPE_COUNT])) for m in mask_r], dtype=np.int64)
        aid = np.where(at == 0, rng.integers(1, 256, n), rng.integers(0, 2, n)).astype(np.int64)
        _, mask_r, rew_r, term_r, trunc_r, _, _ = ref.step_raw(at, aid)
        _, _, rew_f, term_f, _, _, _ = fast.step_fast(at, aid)
        np.testing.assert_array_equal(rew_f, rew_r)
        n_done += int(term_f.sum())
    assert n_done > 0  # 確實跨過了 episode 邊界
