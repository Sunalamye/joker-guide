"""Protocol and accounting checks for the failure diagnostic, without a GPU or engine."""

import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[2] / "scripts" / "diagnose_seeded_failures.py"
SPEC = importlib.util.spec_from_file_location("diagnose_seeded_failures", PATH)
diagnose = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnose)


def state(**changes):
    row = {"episode_step": 0, "ante": 1, "stage": 0, "blind_type": -1, "boss_blind_id": -1,
           "chips": 0, "blind_target": 300, "plays_left": 4, "discards_left": 3, "money": 4,
           "joker_count": 0, "joker_slot_limit": 5, "game_end": 0, "blind_cleared": 0,
           "last_action_type": -1}
    row.update(changes)
    return row


def test_skipped_blind_does_not_enter_the_hazard_denominator():
    ledger = diagnose.EpisodeRecord(11, 1500)
    initial = state()
    skipped = state(episode_step=1, blind_type=0, last_action_type=9)
    assert ledger.observe(initial, skipped, False, 9, 0) is None
    entered = state(episode_step=2, stage=1, blind_type=1, last_action_type=3, blind_target=450)
    assert ledger.observe(skipped, entered, False, 3, 1) is None
    end = state(episode_step=3, stage=4, blind_type=1, last_action_type=1,
                blind_target=450, chips=300, plays_left=0, game_end=2)
    record = ledger.observe(entered, end, True, 17, 0)
    summary = diagnose.summarize([record])
    assert "ante 1 small" not in summary["hazard_by_ante_blind"]
    assert summary["hazard_by_ante_blind"]["ante 1 big"]["encounters"] == 1
    assert summary["hazard_by_ante_blind"]["ante 1 big"]["lost"] == 1
    assert record["terminal_category"] == "hands_exhausted_below_target"


def test_repeated_ante_boss_counts_encounters_without_double_counting_games():
    ledger = diagnose.EpisodeRecord(12, 1500)
    pre = state(ante=4, blind_type=1)
    boss = state(episode_step=1, ante=4, stage=1, blind_type=2, boss_blind_id=1, last_action_type=3)
    cleared = state(episode_step=2, ante=4, stage=2, blind_type=2, boss_blind_id=1,
                    blind_cleared=1, chips=300, last_action_type=1)
    ledger.observe(pre, boss, False, 3, 2)
    ledger.observe(boss, cleared, False, 17, 0)
    # A later encounter can have the same Ante/Boss after Ante-reducing vouchers.
    pre_again = state(episode_step=3, ante=4, blind_type=1)
    ledger.observe(cleared, pre_again, False, 6, 0)
    boss_again = dict(boss, episode_step=4)
    ledger.observe(pre_again, boss_again, False, 3, 2)
    end = dict(boss_again, episode_step=5, stage=4, chips=100, plays_left=0, game_end=2, last_action_type=1)
    record = ledger.observe(boss_again, end, True, 17, 0)
    item = diagnose.summarize([record])["boss_hazard"]["The Wall"]
    assert item["encounters"] == 2
    assert item["games_encountered"] == 1
    assert item["cleared"] == item["lost"] == 1
    assert item["losses_per_encounter"] == 0.5


def test_timeout_in_shop_after_cleared_boss_is_not_a_boss_death():
    ledger = diagnose.EpisodeRecord(13, 1500)
    pre = state(ante=8, blind_type=1)
    boss = state(episode_step=1, ante=8, stage=1, blind_type=2, boss_blind_id=22, last_action_type=3)
    cleared = state(episode_step=2, ante=8, stage=2, blind_type=2, boss_blind_id=22,
                    blind_cleared=1, chips=300, last_action_type=1)
    shop = state(episode_step=1499, ante=8, stage=3, blind_type=2, boss_blind_id=22)
    end = dict(shop, episode_step=1500, stage=4, game_end=2)
    ledger.observe(pre, boss, False, 3, 2)
    ledger.observe(boss, cleared, False, 17, 0)
    ledger.observe(cleared, shop, False, 4, 0)
    record = ledger.observe(shop, end, True, 7, 0)
    assert record["terminal_category"] == "step_limit_reached"
    assert record["loss_location"]["blind"] is None
    assert record["score_fraction_of_target_at_loss"] is None
    assert diagnose.summarize([record])["boss_hazard"]["Violet Vessel"]["lost"] == 0


def test_wins_are_retained_alongside_losses():
    ledger = diagnose.EpisodeRecord(14, 1500, save_actions=True)
    pre = state(ante=8, blind_type=1)
    boss = state(episode_step=1, ante=8, stage=1, blind_type=2, boss_blind_id=22, last_action_type=3)
    cleared = state(episode_step=2, ante=8, stage=2, blind_type=2, boss_blind_id=22,
                    blind_cleared=1, chips=300, last_action_type=1)
    shop = state(episode_step=3, ante=8, stage=3, blind_type=2, boss_blind_id=22)
    end = dict(shop, episode_step=4, stage=4, game_end=1)
    ledger.observe(pre, boss, False, 3, 2)
    ledger.observe(boss, cleared, False, 17, 0)
    ledger.observe(cleared, shop, False, 4, 0)
    record = ledger.observe(shop, end, True, 6, 0)
    assert record["win"] is True and record["loss_location"] is None
    assert record["actions"] == [[3, 2], [17, 0], [4, 0], [6, 0]]
    summary = diagnose.summarize([record])
    assert summary["games"] == summary["wins"] == 1
    assert summary["losses"] == 0


def test_immediate_loss_on_blind_entry_is_still_an_encounter():
    ledger = diagnose.EpisodeRecord(15, 1500)
    pre = state(ante=5, blind_type=1)
    end = state(episode_step=1, ante=5, stage=4, blind_type=2, boss_blind_id=20,
                plays_left=1, game_end=2, last_action_type=3)
    record = ledger.observe(pre, end, True, 3, 2)
    assert record["terminal_category"] == "other_observed_loss"
    assert diagnose.summarize([record])["boss_hazard"]["The Needle"]["encounters"] == 1


def test_exact_requested_seed_count_and_panel_validation():
    seeds = diagnose.validate_seeds([1, 2, 3, 4, 5])
    batches = list(diagnose.seed_batches(seeds, 3))
    assert batches == [([1, 2, 3], [1, 2, 3]), ([4, 5], [4, 5, 5])]
    assert sum(len(counted) for counted, _ in batches) == 5
    for invalid in ([1, 1], [0], [True], [2**64], []):
        with pytest.raises(ValueError):
            diagnose.validate_seeds(invalid)
    with pytest.raises(ValueError, match="has 2 seeds"):
        diagnose.validate_seeds([1, 2], expected=3)


def test_auto_forced_is_rejected_instead_of_silently_disabled():
    with pytest.raises(ValueError, match="auto_forced=True"):
        diagnose.checkpoint_flags({"auto_forced": True})
    flags = diagnose.checkpoint_flags({"smart_tarot": True, "disable_action_types": [2, 0, 1]})
    assert flags["smart_tarot"] is True
    assert flags["disable_action_types"] == [0, 1, 2]


def test_stale_done_info_fails_closed():
    ledger = diagnose.EpisodeRecord(16, 1500)
    with pytest.raises(RuntimeError, match="no terminal outcome"):
        ledger.observe(state(), state(episode_step=1), True, 6, 0)
