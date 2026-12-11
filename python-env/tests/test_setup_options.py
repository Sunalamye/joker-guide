"""joker_core.BatchEnv(deck=..., stake=...) 起始牌組 / 難度選項"""

import numpy as np

from joker_env.obs_schema import ACTION_TYPE_COUNT, HAND_SIZE  # noqa: E402
import pytest

joker_core = pytest.importorskip("joker_core")

DISCARDS = joker_core.INT_FIELDS.index("discards_left")
PLAYS = joker_core.INT_FIELDS.index("plays_left")


def test_default_is_bit_identical_to_explicit_standard_white():
    a = joker_core.BatchEnv(8, seed=3)
    b = joker_core.BatchEnv(8, seed=3, deck="standard", stake="white")
    for x, y in zip(a.reset(), b.reset()):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("name", ["red", "Red Deck", "red_deck", "RED"])
def test_deck_name_spellings(name):
    joker_core.BatchEnv(1, seed=1, deck=name)


@pytest.mark.parametrize("deck,stake", [("purple", "white"), ("red", "platinum")])
def test_unknown_names_rejected(deck, stake):
    with pytest.raises(ValueError):
        joker_core.BatchEnv(1, deck=deck, stake=stake)


def test_red_deck_has_one_more_discard_and_blue_stake_one_fewer():
    # 遊戲的預設牌組是 Red Deck（0.3 版移除了自創的 Standard Deck，"standard" 等於 "red"）
    _, _, std_i, _ = joker_core.BatchEnv(1, seed=5, deck="yellow").reset()  # Yellow：棄牌數不變
    _, _, red_i, _ = joker_core.BatchEnv(1, seed=5, deck="red").reset()
    _, _, def_i, _ = joker_core.BatchEnv(1, seed=5).reset()
    _, _, blue_i, _ = joker_core.BatchEnv(1, seed=5, deck="yellow", stake="blue").reset()
    assert red_i[0, DISCARDS] == std_i[0, DISCARDS] + 1
    assert def_i[0, DISCARDS] == red_i[0, DISCARDS]
    assert blue_i[0, DISCARDS] == std_i[0, DISCARDS] - 1
    assert red_i[0, PLAYS] == std_i[0, PLAYS]


def test_setup_survives_auto_reset():
    """一局結束、在 step 內自動重開時仍沿用同一個牌組"""
    n = 4
    env = joker_core.BatchEnv(n, seed=9, deck="red")
    std_discards = int(joker_core.BatchEnv(1, seed=9, deck="yellow").reset()[2][0, DISCARDS])
    _, mask, _, _ = env.reset()
    rng = np.random.default_rng(0)
    restarted = None
    for _ in range(50_000):
        types = np.array([rng.choice(np.flatnonzero(m[:ACTION_TYPE_COUNT])) for m in mask], dtype=np.int64)
        _, mask, ints, _, done, _ = env.step(types, np.zeros(n, dtype=np.int64))
        if restarted is not None:
            # 新局第一個動作（SELECT_BLIND 或 SKIP_BLIND）之後的棄牌數 = 牌組起始值
            assert ints[restarted, DISCARDS] == std_discards + 1
            return
        if done.any():
            restarted = int(np.flatnonzero(done)[0])
    pytest.fail("no episode finished within the step budget")
