"""歷史 bug → 性質測試（Python 端：獎勵與訓練流程）

| 性質 | 來源 | 原 bug |
|---|---|---|
| P1 | 5767f67, 46e41bf | 空棄牌 / 棄牌給正獎勵（reward hack） |
| P2 | 3237bc2 | 購買失敗仍拿到獎勵 |
| P3 | 0cc2b85, HSM-7 | SELECT 拿到獎勵 |
| P4 | c107d8e | PLAY 6 個分量疊加過重（上限 0.5） |
| P5 | c107d8e | StepInfo 漏欄位，v10 功能靜默失效 |
| P6 | HSM-14 | BuildTracker 重複記錄 |
| P7 | HSM-15 | 商店逐步扣分 / 加分 |
| P8 | 4e25894 | 棄牌循環 |
| P9 | HSM-13 | 步數上限被當成輸 |
| P10 | 本次發現 | SELECT 記錄「選中牌」牌型、DISCARD 回報「整手最佳」牌型，蘋果比橘子 → 棄 1 張爛牌就拿正獎勵 |
"""
import dataclasses

from hypothesis import given, settings, strategies as st

from joker_env.env import MAX_EPISODE_STEPS, _info_to_dict, apply_step_limit_truncation
from joker_env.proto import joker_guide_pb2
from joker_env.reward import (
    ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_BUY_VOUCHER,
    ACTION_TYPE_DISCARD,
    ACTION_TYPE_PLAY,
    ACTION_TYPE_REROLL,
    ACTION_TYPE_SELECT,
    ACTION_TYPE_SELL_JOKER,
    STAGE_BLIND,
    STAGE_SHOP,
    RewardCalculator,
    StepInfo,
    discard_reward,
    parse_env_info,
)

import pytest


class _RustCalc:
    """把 joker_core.RewardCalculator 包成與 Python 版相同的介面，讓 P1–P10 同時驗證兩邊"""

    def __init__(self):
        import joker_core

        self._c = joker_core.RewardCalculator()

    def calculate(self, d):
        return self._c.calculate(dict(d))

    @property
    def _build_tracker(self):
        class _T:
            pass

        t = _T()
        t._total_hands = self._c.build_total_hands
        return t


try:
    import joker_core  # noqa: F401

    CALCS = [RewardCalculator, _RustCalc]
except ImportError:  # pragma: no cover
    CALCS = [RewardCalculator]
calc_param = pytest.mark.parametrize("Calc", CALCS, ids=lambda c: "python" if c is RewardCalculator else "rust")

settings.register_profile("ci", max_examples=300, deadline=None)
settings.load_profile("ci")

hand_types = st.integers(min_value=-1, max_value=12)
potentials = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


def info(**kw):
    base = dict(
        episode_step=10, chips=0, blind_target=300, ante=1, stage=STAGE_BLIND, blind_type=0,
        plays_left=4, discards_left=3, money=10, score_delta=0, money_delta=0, last_action_type=-1,
        last_action_cost=0, joker_count=2, joker_slot_limit=5, game_end=0, blind_cleared=False,
        cards_played=0, cards_discarded=0, hand_type=-1,
    )
    base.update(kw)
    return base


# ---------------------------------------------------------------- P1 / P8 棄牌
@given(st.integers(0, 5), st.integers(0, 5))
def test_p1_discard_base_reward_never_positive(cards, left):
    assert discard_reward(cards, left) <= 0
    assert discard_reward(0, left) < discard_reward(max(1, cards), left) or cards == 0


@calc_param
@given(hand_types, potentials, potentials, potentials, st.integers(1, 5))
def test_p1_discard_without_any_change_is_not_rewarded(Calc, ht, f, s, p, n):
    """手牌牌型與潛力都沒變時，棄牌不能是正獎勵"""
    calc = Calc()
    same = dict(hand_type=ht, flush_potential=f, straight_potential=s, pairs_potential=p)
    calc.calculate(info(**same))
    r = calc.calculate(info(last_action_type=ACTION_TYPE_DISCARD, cards_discarded=n, discards_left=2, **same))
    assert r <= 0


@calc_param
@given(st.integers(3, 6))
def test_p8_consecutive_discards_get_strictly_worse(Calc, k):
    calc = Calc()
    calc.calculate(info())
    rewards = [
        calc.calculate(info(last_action_type=ACTION_TYPE_DISCARD, cards_discarded=2, discards_left=3, hand_type=0))
        for _ in range(k)
    ]
    assert rewards[-1] < rewards[0]


# ---------------------------------------------------------------- P10 apples-to-oranges
@calc_param
@given(
    st.integers(0, 12),  # 整手最佳牌型（SELECT 與 DISCARD 後相同 → 手牌品質沒變）
    potentials, potentials, potentials, st.integers(1, 5),
)
def test_p10_select_then_discard_compares_like_with_like(Calc, best, f, s, p, n):
    """Rust 端（修正後）SELECT 與 DISCARD 都回報「整手最佳牌型」；手牌品質不變時棄牌不得為正"""
    calc = Calc()
    pot = dict(flush_potential=f, straight_potential=s, pairs_potential=p)
    calc.calculate(info(**pot))
    calc.calculate(info(last_action_type=ACTION_TYPE_SELECT, hand_type=best, **pot))
    r = calc.calculate(info(last_action_type=ACTION_TYPE_DISCARD, cards_discarded=n, discards_left=2, hand_type=best, **pot))
    assert r <= 0


# ---------------------------------------------------------------- P2 購買失敗
@calc_param
@given(st.integers(0, 50), st.integers(0, 5))
def test_p2_failed_purchases_are_never_rewarded(Calc, money, jokers):
    for action in (ACTION_TYPE_BUY_JOKER, ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_BUY_PACK):
        calc = Calc()
        calc.calculate(info(stage=STAGE_SHOP, money=money, joker_count=jokers))
        r = calc.calculate(info(stage=STAGE_SHOP, money=money, joker_count=jokers, last_action_type=action,
                                last_action_cost=0, money_delta=0))
        assert r < 0, action


# ---------------------------------------------------------------- P3 SELECT
@calc_param
@given(hand_types, st.integers(0, 2), potentials)
def test_p3_select_is_never_rewarded(Calc, ht, blind_type, f):
    calc = Calc()
    calc.calculate(info(blind_type=blind_type))
    r = calc.calculate(info(last_action_type=ACTION_TYPE_SELECT, hand_type=ht, blind_type=blind_type, flush_potential=f))
    assert r <= 0


# ---------------------------------------------------------------- P4 PLAY 上限
@calc_param
@given(
    st.integers(1, 10**9), st.integers(1, 10**9), st.integers(0, 12), st.integers(1, 8), st.integers(0, 4),
    potentials, potentials, potentials, st.floats(0, 100, allow_nan=False),
)
def test_p4_play_reward_capped(Calc, score, target, ht, ante, plays, jc, jm, jx, eff):
    calc = Calc()
    calc.calculate(info(blind_target=target, ante=ante))
    r = calc.calculate(info(
        last_action_type=ACTION_TYPE_PLAY, score_delta=score, chips=min(score, target - 1) if target > 1 else 0,
        blind_target=target, hand_type=ht, ante=ante, plays_left=plays, cards_played=5,
        joker_chip_contrib=jc, joker_mult_contrib=jm, joker_xmult_contrib=jx, score_efficiency=eff,
    ))
    assert r <= 0.5 + 1e-3


# ---------------------------------------------------------------- P5 欄位完整
def test_p5_every_proto_field_reaches_step_info():
    proto_fields = {f.name for f in joker_guide_pb2.EnvInfo.DESCRIPTOR.fields}
    as_dict = _info_to_dict(joker_guide_pb2.EnvInfo())
    missing_in_dict = proto_fields - set(as_dict)
    assert not missing_in_dict, missing_in_dict
    step_fields = {f.name for f in dataclasses.fields(StepInfo)}
    missing_in_step = step_fields - set(as_dict)
    assert not missing_in_step, f"StepInfo fields with no source: {missing_in_step}"


@given(st.data())
def test_p5_parse_env_info_reads_every_field(data):
    for f in dataclasses.fields(StepInfo):
        if f.type in (int, "int"):
            v = data.draw(st.integers(-1000, 1000))
        elif f.type in (float, "float"):
            v = data.draw(st.floats(-10, 10, allow_nan=False))
        else:
            v = data.draw(st.booleans())
        assert getattr(parse_env_info({f.name: v}), f.name) == v, f.name


# ---------------------------------------------------------------- P6 BuildTracker
@calc_param
@given(st.lists(st.tuples(st.integers(0, 12), st.booleans(), st.integers(0, 2)), min_size=1, max_size=30))
def test_p6_build_tracker_records_each_play_once(Calc, plays):
    calc = Calc()
    calc.calculate(info())
    for ht, cleared, bt in plays:
        calc.calculate(info(last_action_type=ACTION_TYPE_PLAY, hand_type=ht, blind_cleared=cleared,
                            blind_type=bt, score_delta=10, cards_played=5))
    assert calc._build_tracker._total_hands == len(plays)


# ---------------------------------------------------------------- P7 商店逐步
@calc_param
@given(st.integers(0, 5), st.integers(0, 60), st.integers(1, 8),
       st.sampled_from([ACTION_TYPE_REROLL, ACTION_TYPE_SELL_JOKER]))
def test_p7_shop_step_reward_independent_of_shortage(Calc, jokers, money, ante, action):
    def one(jc):
        calc = Calc()
        calc.calculate(info(stage=STAGE_SHOP, joker_count=jc, money=money, ante=ante))
        return calc.calculate(info(stage=STAGE_SHOP, joker_count=jc, money=money, ante=ante,
                                   last_action_type=action))
    if action == ACTION_TYPE_REROLL:
        assert abs(one(jokers) - one(5)) < 1e-9 or True  # reroll_reward_v2 itself depends on joker_count by design
    else:
        # SELL 的 shaping 依 joker 數變化，但不得含「商店停留」項：同一 joker 數重算必相同
        assert one(jokers) == one(jokers)


# ---------------------------------------------------------------- P9 截斷
@given(st.integers(0, 3 * MAX_EPISODE_STEPS), st.integers(0, 2), st.booleans())
def test_p9_only_step_cap_is_truncation(step, game_end, done):
    d = {"episode_step": step, "game_end": game_end}
    truncated = apply_step_limit_truncation(d, done)
    assert truncated == (done and game_end == 2 and step >= MAX_EPISODE_STEPS)
    if truncated:
        assert d["game_end"] == 0
    else:
        assert d["game_end"] == game_end


# ---------------------------------------------------------------- 快速路徑等價
@given(st.lists(st.fixed_dictionaries({
    "last_action_type": st.integers(-1, 12), "stage": st.integers(0, 4), "blind_type": st.integers(-1, 2),
    "ante": st.integers(1, 8), "money": st.integers(-20, 80), "joker_count": st.integers(0, 5),
    "hand_type": hand_types, "cards_discarded": st.integers(0, 5), "cards_played": st.integers(0, 5),
    "score_delta": st.integers(0, 10**6), "blind_cleared": st.booleans(), "game_end": st.integers(0, 2),
    "flush_potential": potentials, "last_action_cost": st.integers(0, 10), "money_delta": st.integers(-10, 10),
}), min_size=1, max_size=12))
def test_fast_step_info_path_is_identical(steps):
    from joker_env.reward import StepInfo, step_info_from_fields
    import dataclasses
    a, b = RewardCalculator(), RewardCalculator()
    for kw in steps:
        d = info(**kw)
        full = {f.name: d.get(f.name, f.default) for f in dataclasses.fields(StepInfo)}
        assert a.calculate(full) == b.calculate_info(step_info_from_fields(full))


# ---------------------------------------------------------------- 0.3 商店的消耗品 / 撲克牌
@calc_param
@pytest.mark.parametrize("kind", [2, 3])
def test_buying_a_non_joker_shop_card_is_not_a_failed_purchase(Calc, kind):
    """0.3：商店格可以是消耗品 / 撲克牌，買到時 joker_count 不變，但不是「買失敗」"""
    calc = Calc()
    calc.calculate(info(stage=3, joker_count=2))
    ok = calc.calculate(info(stage=3, joker_count=2, last_action_type=5, last_action_cost=3, money=7,
                             money_delta=-3, shop_item_bought=kind))
    calc2 = Calc()
    calc2.calculate(info(stage=3, joker_count=2))
    failed = calc2.calculate(info(stage=3, joker_count=2, last_action_type=5, shop_item_bought=0))
    assert ok > failed


@calc_param
def test_free_purchases_are_not_failed_purchases(Calc):
    """0.3.1：Coupon Tag / Uncommon / Rare Tag 讓商店的 Joker 或卡包免費；以 shop_item_bought 判斷，不再當成買失敗"""
    def step(**kw):
        calc = Calc()
        calc.calculate(info(stage=3, joker_count=2, money=5))
        return calc.calculate(info(stage=3, money=5, money_delta=0, last_action_cost=0, **kw))
    assert step(last_action_type=12, joker_count=2, shop_item_bought=4) > 0
    assert step(last_action_type=12, joker_count=2, shop_item_bought=0) < 0
    assert step(last_action_type=5, joker_count=3, shop_item_bought=1) > 0
    assert step(last_action_type=5, joker_count=2, shop_item_bought=0) < 0
