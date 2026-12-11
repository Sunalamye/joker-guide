"""Regression tests for Python-side hidden state machines (HSM-13 ~ HSM-16)."""
from joker_env.callbacks import EntropyScheduleCallback
from joker_env.env import MAX_EPISODE_STEPS, apply_step_limit_truncation
from joker_env.reward import (
    ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PLAY,
    ACTION_TYPE_REROLL,
    BLIND_BIG,
    STAGE_BLIND,
    STAGE_PRE_BLIND,
    STAGE_SHOP,
    RewardCalculator,
)


def _info(**kw):
    base = dict(
        episode_step=10, chips=0, mult=0, blind_target=300, ante=1, stage=STAGE_SHOP, blind_type=0,
        plays_left=4, discards_left=3, money=10, score_delta=0, money_delta=0, last_action_type=-1,
        last_action_cost=0, joker_count=0, joker_slot_limit=5, game_end=0, blind_cleared=False,
        cards_played=0, cards_discarded=0, hand_type=-1,
    )
    base.update(kw)
    return base


def test_hsm13_step_limit_is_truncation_not_loss():
    info = {"game_end": 2, "episode_step": MAX_EPISODE_STEPS}
    assert apply_step_limit_truncation(info, True) is True
    assert info["game_end"] == 0
    real_loss = {"game_end": 2, "episode_step": 120}
    assert apply_step_limit_truncation(real_loss, True) is False
    assert real_loss["game_end"] == 2


def test_hsm14_blind_clear_records_hand_once():
    calc = RewardCalculator()
    calc.calculate(_info(stage=STAGE_BLIND))
    calc.calculate(_info(stage=STAGE_BLIND, last_action_type=ACTION_TYPE_PLAY, blind_cleared=True,
                         blind_type=BLIND_BIG, hand_type=4, cards_played=5, score_delta=500))
    assert calc._build_tracker._total_hands == 1


def test_hsm15_shop_steps_are_not_charged_per_step():
    calc = RewardCalculator()
    calc.calculate(_info())
    # Lingering in the shop (e.g. rerolling) with 0 jokers no longer bleeds reward every step
    r = calc.calculate(_info(last_action_type=ACTION_TYPE_REROLL, last_action_cost=0, money=10))
    calc2 = RewardCalculator()
    calc2.calculate(_info(joker_count=1))
    r_full = calc2.calculate(_info(last_action_type=ACTION_TYPE_REROLL, last_action_cost=0, money=10, joker_count=1))
    assert abs(r - r_full) < 1e-9, "per-step shop reward must not depend on joker shortage"
    # The shortage is charged once when leaving the shop
    leave = calc.calculate(_info(last_action_type=ACTION_TYPE_NEXT_ROUND, stage=STAGE_PRE_BLIND))
    assert leave < 0


def test_hsm16_entropy_schedule_relative_to_run_start():
    cb = EntropyScheduleCallback(initial_ent=0.06, final_ent=0.025, total_steps=1000, start_steps=22_000_000)

    class _M:
        ent_coef = None

    cb.model = _M()
    cb.num_timesteps = 22_000_000
    cb._on_step()
    assert abs(cb.model.ent_coef - 0.06) < 1e-9


def test_fast_ppo_entropy_schedule_continues_on_resume():
    """HSM-16（fast_ppo 版）：中斷後用剩餘步數續訓，熵係數必須與不中斷時相同"""
    from joker_env.fast_ppo import entropy_coef

    for done in (0, 123_456, 500_000, 999_999):
        uninterrupted = entropy_coef(done, 0, 1_000_000, 0.06, 0.025)
        resumed = entropy_coef(done, done, 1_000_000 - done, 0.06, 0.025)
        assert resumed == uninterrupted
    assert entropy_coef(0, 0, 10, 0.06, 0.025) == 0.06
    assert abs(entropy_coef(10, 0, 10, 0.06, 0.025) - 0.025) < 1e-12
