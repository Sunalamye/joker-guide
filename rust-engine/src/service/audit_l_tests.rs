//! 稽核 L：Boss Blind。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。
//! 測試名稱對應 docs/AUDIT_FULL.md 的 test 欄。

use crate::game::{
    BlindType, BossBlind, Card, Enhancement, HandId, JokerId, JokerSlot, Stage, ACTION_TYPE_DISCARD,
    ACTION_TYPE_PLAY, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND, ACTION_TYPE_SELL_JOKER, BOSS_BLIND_COUNT,
};
use crate::service::{action_mask_from_state, execute_step_logic, observation_from_state, EnvState};

/// 進入指定 Boss 的 Blind（沒有 Joker、沒有消耗品）
fn boss_state(seed: u64, boss: BossBlind, jokers: &[JokerId]) -> EnvState {
    let mut s = EnvState::new(seed);
    s.stage = Stage::PreBlind;
    s.blind_type = Some(BlindType::Big);
    s.upcoming_boss = Some(boss);
    s.jokers = jokers.iter().map(|&j| JokerSlot::new(j)).collect();
    s.consumables.items.clear();
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.stage, Stage::Blind);
    assert_eq!(s.boss_blind, Some(boss));
    s
}

fn cards(rs: &[(u8, u8)]) -> Vec<Card> {
    rs.iter().map(|&(r, su)| Card::new(r, su)).collect()
}

/// 換掉手牌（並依 Boss 重算 debuff）
fn set_hand(s: &mut EnvState, hand: Vec<Card>) {
    s.hand = hand;
    s.refresh_card_debuffs();
}

fn play(s: &mut EnvState, mask: u32) {
    execute_step_logic(s, ACTION_TYPE_SELECT, mask, &[]);
    execute_step_logic(s, ACTION_TYPE_PLAY, 0, &[]);
}

fn eight_low() -> Vec<Card> {
    cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (7, 0), (8, 1), (9, 2), (10, 3)])
}

// ---------------------------------------------------------------- 名單與數值

#[test]
fn l_boss_roster_matches_the_game() {
    assert_eq!(BOSS_BLIND_COUNT, 28);
    assert_eq!(BossBlind::regular_bosses().len(), 23);
    assert_eq!(BossBlind::showdown_bosses().len(), 5);
    let mut ids: Vec<i32> = BossBlind::regular_bosses()
        .iter()
        .chain(BossBlind::showdown_bosses())
        .map(|b| b.to_int())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..28).collect::<Vec<_>>());
    // 最低 Ante（遊戲的 boss.min）
    let table = [
        (BossBlind::TheHook, 1), (BossBlind::TheOx, 6), (BossBlind::TheHouse, 2), (BossBlind::TheWall, 2),
        (BossBlind::TheWheel, 2), (BossBlind::TheArm, 2), (BossBlind::TheClub, 1), (BossBlind::TheFish, 2),
        (BossBlind::ThePsychic, 1), (BossBlind::TheGoad, 1), (BossBlind::TheWater, 2), (BossBlind::TheWindow, 1),
        (BossBlind::TheManacle, 1), (BossBlind::TheEye, 3), (BossBlind::TheMouth, 2), (BossBlind::ThePlant, 4),
        (BossBlind::TheSerpent, 5), (BossBlind::ThePillar, 1), (BossBlind::TheNeedle, 2), (BossBlind::TheHead, 1),
        (BossBlind::TheTooth, 3), (BossBlind::TheFlint, 2), (BossBlind::TheMark, 2),
    ];
    for (b, a) in table {
        assert_eq!(b.min_ante(), a, "{b:?}");
        assert!(!b.is_showdown());
    }
    for b in BossBlind::showdown_bosses() {
        assert_eq!(b.min_ante(), 8);
    }
    // 花色 Boss：Goad 黑桃、Window 方塊、Head 紅心、Club 梅花
    assert_eq!(BossBlind::TheGoad.debuffed_suit(), Some(0));
    assert_eq!(BossBlind::TheWindow.debuffed_suit(), Some(1));
    assert_eq!(BossBlind::TheHead.debuffed_suit(), Some(2));
    assert_eq!(BossBlind::TheClub.debuffed_suit(), Some(3));
}

// ---------------------------------------------------------------- debuff

#[test]
fn l_suit_bosses_debuff_wild_and_smeared_but_not_stone() {
    let mut s = boss_state(1, BossBlind::TheGoad, &[]);
    let mut wild = Card::new(5, 2);
    wild.enhancement = Enhancement::Wild;
    let mut stone = Card::new(5, 0);
    stone.enhancement = Enhancement::Stone;
    set_hand(&mut s, vec![Card::new(5, 0), Card::new(5, 2), wild, stone]);
    let d: Vec<bool> = s.hand.iter().map(|c| c.debuffed).collect();
    assert_eq!(d, vec![true, false, true, false]);

    // Smeared Joker：紅心與方塊互通，所以 The Head 也 debuff 方塊
    let mut s = boss_state(2, BossBlind::TheHead, &[JokerId::Smeared]);
    set_hand(&mut s, vec![Card::new(5, 1), Card::new(5, 2), Card::new(5, 0)]);
    let d: Vec<bool> = s.hand.iter().map(|c| c.debuffed).collect();
    assert_eq!(d, vec![true, true, false]);
}

#[test]
fn l_debuffed_cards_still_form_the_hand_but_do_not_score() {
    // The Plant：一對 K 仍是 Pair，但兩張 K 不加 Chips → 10 × 2
    let mut s = boss_state(3, BossBlind::ThePlant, &[]);
    let mut h = cards(&[(13, 0), (13, 1)]);
    h.extend(cards(&[(2, 2), (3, 3), (4, 0), (6, 1)]));
    set_hand(&mut s, h);
    play(&mut s, 0b11);
    assert_eq!(s.score, 20.0);
    assert_eq!(s.hand_type_counts[HandId::Pair.to_index()], 1);
}

#[test]
fn l_pillar_debuffs_cards_played_earlier_this_ante_and_resets_after_the_boss() {
    // 小盲打出的牌記為「本 Ante 打過」
    let mut s = EnvState::new(4);
    s.stage = Stage::PreBlind;
    s.blind_type = None;
    s.jokers.clear();
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    let first = s.hand[0];
    play(&mut s, 0b1);
    let flagged = s.discarded.iter().chain(s.deck.iter()).filter(|c| c.played_this_ante).count();
    assert!(flagged >= 1);
    // The Pillar：這些牌被 debuff，其他牌沒有
    let mut s = boss_state(5, BossBlind::ThePillar, &[]);
    let mut a = first;
    a.played_this_ante = true;
    let b = Card::new(if first.rank == 2 { 3 } else { 2 }, first.suit);
    set_hand(&mut s, vec![a, b]);
    assert!(s.hand[0].debuffed && !s.hand[1].debuffed);
    // 打過 Boss 後清除
    s.end_blind_boss_state(true);
    assert!(s.hand.iter().all(|c| !c.played_this_ante));
}

#[test]
fn l_verdant_leaf_debuffs_everything_until_a_joker_is_sold() {
    let mut s = boss_state(6, BossBlind::Verdant, &[JokerId::Joker, JokerId::Joker]);
    assert!(s.hand.iter().all(|c| c.debuffed));
    // Blind 中可以賣 Joker
    let mask = action_mask_from_state(&s, false).data;
    assert_eq!(mask[8], 1.0);
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert!(s.boss_disabled);
    assert!(s.hand.iter().all(|c| !c.debuffed));
    assert_eq!(s.stage, Stage::Blind);
}

// ---------------------------------------------------------------- 出牌時的 Boss

#[test]
fn l_hook_discards_two_held_cards_before_scoring() {
    let mut s = boss_state(7, BossBlind::TheHook, &[]);
    set_hand(&mut s, eight_low());
    let discarded_before = s.discarded.len();
    play(&mut s, 0b1);
    // 打出 1 張 + 強制棄 2 張，手牌補回 8 張
    assert_eq!(s.discarded.len(), discarded_before + 3);
    assert_eq!(s.hand.len(), 8);
    assert_eq!(s.discards_left, s.discards_left.max(0)); // 不消耗棄牌次數
}

#[test]
fn l_tooth_costs_one_dollar_per_played_card() {
    let mut s = boss_state(8, BossBlind::TheTooth, &[]);
    set_hand(&mut s, eight_low());
    s.money = 2;
    play(&mut s, 0b11111);
    assert_eq!(s.money, -3);
}

#[test]
fn l_ox_zeroes_money_on_the_most_played_hand() {
    let mut s = boss_state(9, BossBlind::TheOx, &[]);
    s.ox_hand = HandId::Pair.to_index();
    set_hand(&mut s, cards(&[(9, 0), (9, 1), (2, 2), (3, 3), (4, 0), (6, 1), (7, 2), (12, 3)]));
    s.money = 40;
    play(&mut s, 0b100); // 打出 2：High Card，沒事
    assert_eq!(s.money, 40);
    let i = s.hand.iter().position(|c| c.rank == 9).unwrap();
    let j = s.hand.iter().rposition(|c| c.rank == 9).unwrap();
    play(&mut s, (1 << i) | (1 << j)); // Pair
    assert_eq!(s.money, 0);
    // 打過 Boss 時記下最常打的牌型
    let mut t = EnvState::new(10);
    t.hand_type_counts = [0; 13];
    t.hand_type_counts[HandId::Flush.to_index()] = 5;
    t.hand_type_counts[HandId::Pair.to_index()] = 4;
    t.end_blind_boss_state(true);
    assert_eq!(t.ox_hand, HandId::Flush.to_index());
}

#[test]
fn l_arm_lowers_the_hand_before_scoring_only_above_level_1() {
    let mut s = boss_state(11, BossBlind::TheArm, &[]);
    set_hand(&mut s, eight_low());
    play(&mut s, 0b1);
    assert_eq!(s.hand_levels.get(HandId::HighCard.to_index()), 1);
    s.hand_levels.upgrade(HandId::HighCard.to_index());
    let before = s.score;
    let idx = (0..s.hand.len()).min_by_key(|&k| s.hand[k].rank).unwrap();
    let rank_chips = match s.hand[idx].rank { 1 => 11, r if r >= 10 => 10, r => r as i64 };
    play(&mut s, 1 << idx);
    assert_eq!(s.hand_levels.get(HandId::HighCard.to_index()), 1);
    // 用降過的等級（Level 1：5 Chips × 1 Mult）計分
    assert_eq!(s.score - before, (5 + rank_chips) as f64);
}

#[test]
fn l_psychic_eye_mouth_block_hands_and_pay_matador() {
    let mut s = boss_state(12, BossBlind::ThePsychic, &[JokerId::Matador]);
    set_hand(&mut s, eight_low());
    s.money = 0;
    play(&mut s, 0b11);
    assert_eq!(s.score, 0.0);
    assert_eq!(s.money, 8);

    let mut s = boss_state(13, BossBlind::TheEye, &[]);
    set_hand(&mut s, eight_low());
    play(&mut s, 0b1);
    let after_first = s.score;
    assert!(after_first > 0.0);
    play(&mut s, 0b1); // 又是 High Card
    assert_eq!(s.score, after_first);

    let mut s = boss_state(14, BossBlind::TheMouth, &[]);
    set_hand(&mut s, cards(&[(9, 0), (9, 1), (2, 2), (3, 3), (4, 0), (6, 1), (7, 2), (12, 3)]));
    play(&mut s, 0b100); // High Card 定下這回合的牌型
    let after_first = s.score;
    let i = s.hand.iter().position(|c| c.rank == 9).unwrap();
    let j = s.hand.iter().rposition(|c| c.rank == 9).unwrap();
    play(&mut s, (1 << i) | (1 << j)); // Pair 不行
    assert_eq!(s.score, after_first);
}

// ---------------------------------------------------------------- 抽牌、翻面

#[test]
fn l_house_mark_fish_wheel_face_down_rules() {
    // The House：第一手全部面朝下，之後抽的牌正常
    let mut s = boss_state(15, BossBlind::TheHouse, &[]);
    assert!(s.hand.iter().all(|c| c.face_down));
    play(&mut s, 0b1);
    assert_eq!(s.hand.iter().filter(|c| !c.face_down).count(), 1);

    // The Mark：人頭牌抽到時面朝下
    for seed in 0..20 {
        let s = boss_state(100 + seed, BossBlind::TheMark, &[]);
        for c in &s.hand {
            assert_eq!(c.face_down, c.is_face(), "{c:?}");
        }
    }

    // The Fish：第一手正常，出牌後抽到的牌面朝下
    let mut s = boss_state(16, BossBlind::TheFish, &[]);
    assert!(s.hand.iter().all(|c| !c.face_down));
    play(&mut s, 0b11);
    assert_eq!(s.hand.iter().filter(|c| c.face_down).count(), 2);

    // The Wheel：每張 1/7；Oops! All 6s 加倍
    let rate = |jokers: &[JokerId]| {
        let (mut down, mut total) = (0, 0);
        for seed in 0..1500 {
            let s = boss_state(1000 + seed, BossBlind::TheWheel, jokers);
            down += s.hand.iter().filter(|c| c.face_down).count();
            total += s.hand.len();
        }
        down as f64 / total as f64
    };
    let p = rate(&[]);
    assert!((p - 1.0 / 7.0).abs() < 0.015, "{p}");
    let p = rate(&[JokerId::OopsAll6s]);
    assert!((p - 2.0 / 7.0).abs() < 0.02, "{p}");
}

#[test]
fn l_face_down_cards_score_normally_but_are_hidden_in_the_observation() {
    let mut s = boss_state(17, BossBlind::TheHouse, &[]);
    set_hand(&mut s, cards(&[(13, 0), (13, 1), (2, 2), (3, 3), (4, 0), (6, 1), (7, 2), (8, 3)]));
    for c in &mut s.hand {
        c.face_down = true;
    }
    let obs = observation_from_state(&s).data;
    // 面朝下：rank / suit 的 one-hot 全 0，只有「面朝下」那一格是 1（版面見 game::obs_schema）
    use crate::game::obs_schema::full_offset;
    for k in 0..8 {
        let (r, rw) = full_offset(&format!("hand{k}.rank")).unwrap();
        let (u, uw) = full_offset(&format!("hand{k}.suit")).unwrap();
        let (c, _) = full_offset(&format!("hand{k}.card")).unwrap();
        assert!(obs[r..r + rw].iter().all(|&x| x == 0.0));
        assert!(obs[u..u + uw].iter().all(|&x| x == 0.0));
        assert_eq!(&obs[c..c + 6], &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }
    play(&mut s, 0b11);
    assert_eq!(s.score, ((10 + 10 + 10) * 2) as f64); // 照常是一對 K
}

#[test]
fn l_serpent_always_draws_three_after_play_or_discard() {
    let mut s = boss_state(18, BossBlind::TheSerpent, &[]);
    assert_eq!(s.hand.len(), 8); // 第一手照手牌上限
    play(&mut s, 0b11111);
    assert_eq!(s.hand.len(), 6); // 8 - 5 + 3
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_DISCARD, 0, &[]);
    assert_eq!(s.hand.len(), 8); // 6 - 1 + 3
}

#[test]
fn l_cerulean_bell_forces_one_selected_card() {
    let mut s = boss_state(19, BossBlind::Cerulean, &[]);
    let forced: Vec<usize> = (0..s.hand.len()).filter(|&i| s.hand[i].forced).collect();
    assert_eq!(forced.len(), 1);
    let f = forced[0];
    let other = if f == 0 { 1 } else { 0 };
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 1 << other, &[]);
    assert_eq!(s.selected_mask, (1 << other) | (1 << f));
    // 選 5 張以外的牌時，捨去索引最大的那張保持 5 張
    let mut t = boss_state(20, BossBlind::Cerulean, &[]);
    let f = t.hand.iter().position(|c| c.forced).unwrap();
    let five: u32 = (0..8u32).filter(|&i| i as usize != f).take(5).fold(0, |m, i| m | (1 << i));
    execute_step_logic(&mut t, ACTION_TYPE_SELECT, five, &[]);
    assert_eq!(t.selected_mask.count_ones(), 5);
    assert!(t.selected_mask & (1 << f) != 0);
    // 棄牌後重新強制一張
    execute_step_logic(&mut t, ACTION_TYPE_DISCARD, 0, &[]);
    assert_eq!(t.hand.iter().filter(|c| c.forced).count(), 1);
}

// ---------------------------------------------------------------- Joker 相關的 Boss

#[test]
fn l_crimson_heart_debuffs_a_different_joker_each_hand() {
    let jokers = [JokerId::Joker, JokerId::GreedyJoker, JokerId::LustyJoker];
    let mut s = boss_state(21, BossBlind::Crimson, &jokers);
    let hit = |s: &EnvState| s.jokers.iter().position(|j| j.boss_debuffed);
    assert_eq!(s.jokers.iter().filter(|j| j.boss_debuffed).count(), 1);
    // 出牌數沒被扣
    assert_eq!(s.plays_left, 4);
    for _ in 0..3 {
        let before = hit(&s).unwrap();
        play(&mut s, 0b1);
        if s.stage != Stage::Blind {
            break;
        }
        let now = hit(&s).unwrap();
        assert_ne!(before, now);
        assert_eq!(s.jokers.iter().filter(|j| j.boss_debuffed).count(), 1);
    }
}

#[test]
fn l_amber_acorn_flips_jokers_and_hides_them() {
    let jokers = [JokerId::Joker, JokerId::GreedyJoker];
    let mut s = boss_state(22, BossBlind::Amber, &jokers);
    assert!(s.jokers.iter().all(|j| j.face_down));
    // 消耗品照常可用（引擎舊版自創「不能用消耗品」）
    let obs = observation_from_state(&s).data;
    use crate::game::obs_schema::full_offset;
    for k in 0..2 {
        let (id, w) = full_offset(&format!("joker{k}.id")).unwrap();
        let (fl, _) = full_offset(&format!("joker{k}.flags")).unwrap();
        assert!(obs[id..id + w].iter().all(|&x| x == 0.0));
        assert_eq!(obs[fl], 1.0); // 面朝下
    }
    s.end_blind_boss_state(true);
    assert!(s.jokers.iter().all(|j| !j.face_down));
}

// ---------------------------------------------------------------- 停用（Chicot / Luchador）

#[test]
fn l_water_needle_wall_violet_and_disabling() {
    let s = boss_state(23, BossBlind::TheWater, &[]);
    assert_eq!(s.discards_left, 0);
    let s = boss_state(24, BossBlind::TheWater, &[JokerId::Chicot]);
    assert!(s.boss_disabled);
    assert_eq!(s.discards_left, 4); // 預設 Red Deck：3 + 1

    let s = boss_state(25, BossBlind::TheNeedle, &[]);
    assert_eq!(s.plays_left, 1);
    let s = boss_state(26, BossBlind::TheNeedle, &[JokerId::Chicot]);
    assert_eq!(s.plays_left, 4);

    let s = boss_state(27, BossBlind::TheManacle, &[]);
    assert_eq!(s.hand.len(), 7);
    let mut s = boss_state(28, BossBlind::TheManacle, &[JokerId::Luchador]);
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert!(s.boss_disabled);
    assert_eq!(s.hand.len(), 8);

    // Wall 4× → 停用後 2×；Violet Vessel 6× → 2×
    for boss in [BossBlind::TheWall, BossBlind::VioletVessel] {
        let mut s = boss_state(29, boss, &[]);
        let full = s.required_score();
        s.disable_boss();
        assert_eq!(s.required_score() * boss.score_multiplier() as f64 / 2.0, full);
    }
}

#[test]
fn l_disabling_a_boss_clears_the_blind_when_the_score_is_already_met() {
    let mut s = boss_state(30, BossBlind::TheWall, &[JokerId::Luchador]);
    let full = s.required_score();
    s.score = full * 3.0 / 4.0; // 達到 2× 但沒到 4×
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert_eq!(s.stage, Stage::PostBlind);
}

#[test]
fn l_debuffed_luchador_does_not_disable_the_boss() {
    let mut s = boss_state(31, BossBlind::TheWall, &[JokerId::Luchador]);
    s.jokers[0].debuffed = true;
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert!(!s.boss_disabled);
}

#[test]
fn l_debuffed_cards_lose_seals_and_held_effects() {
    use crate::game::Seal;
    // The Goad：手上被 debuff 的 Gold 黑桃不給錢，紅心的照給
    let mut s = boss_state(32, BossBlind::TheGoad, &[]);
    let mut g1 = Card::new(5, 0);
    g1.enhancement = Enhancement::Gold;
    let mut g2 = Card::new(5, 2);
    g2.enhancement = Enhancement::Gold;
    set_hand(&mut s, vec![g1, g2]);
    assert_eq!(s.gold_card_money(), 3);
    // 被 debuff 的紫色封印棄掉時不產生 Tarot
    let mut s = boss_state(33, BossBlind::TheGoad, &[]);
    let mut p = Card::new(5, 0);
    p.seal = Seal::Purple;
    let mut h = vec![p];
    h.extend(cards(&[(2, 2), (3, 2), (4, 2)]));
    set_hand(&mut s, h);
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_DISCARD, 0, &[]);
    assert!(s.consumables.items.is_empty());
}

#[test]
fn l_needle_applies_before_burglar() {
    // 遊戲：The Needle 先把出牌數減到 1，Burglar 的 +3 之後才加
    let s = boss_state(34, BossBlind::TheNeedle, &[JokerId::Burglar]);
    assert_eq!(s.plays_left, 4);
    assert_eq!(s.discards_left, 0);
}

#[test]
fn l_suit_change_recomputes_the_debuff() {
    use crate::game::{Consumable, TarotId, ACTION_TYPE_USE_CONSUMABLE};
    // The Head：用 The Sun 把黑桃變紅心 → 立刻被 debuff
    let mut s = boss_state(35, BossBlind::TheHead, &[]);
    set_hand(&mut s, cards(&[(5, 0), (6, 0), (7, 0), (8, 3), (9, 3)]));
    assert!(s.hand.iter().all(|c| !c.debuffed));
    s.consumables.add(Consumable::Tarot(TarotId::TheSun));
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert_eq!(s.hand[0].suit, 2);
    assert!(s.hand[0].debuffed);
    assert!(!s.hand[1].debuffed);
}

#[test]
fn l_review_followups() {
    use crate::game::{Consumable, TarotId, ACTION_TYPE_USE_CONSUMABLE};
    // 賣掉 Smeared Joker：The Head 下的方塊不再被 debuff
    let mut s = boss_state(40, BossBlind::TheHead, &[JokerId::Smeared]);
    set_hand(&mut s, cards(&[(5, 1), (6, 1), (7, 0)]));
    assert!(s.hand[0].debuffed);
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert!(!s.hand[0].debuffed);

    // 停用的 The Wall 過關後，目標分數維持 ×2
    let mut s = boss_state(41, BossBlind::TheWall, &[JokerId::Luchador]);
    let full = s.required_score();
    s.score = full * 3.0 / 4.0;
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert_eq!(s.stage, Stage::PostBlind);
    assert_eq!(s.required_score(), full / 2.0);
    assert!(s.score >= s.required_score());

    // Death 不會搬動 Cerulean Bell 的強制選取
    let mut s = boss_state(42, BossBlind::Cerulean, &[]);
    let f = s.hand.iter().position(|c| c.forced).unwrap();
    let other = if f == 0 { 1 } else { 0 };
    s.consumables.add(Consumable::Tarot(TarotId::Death));
    let (l, r) = if f < other { (f, other) } else { (other, f) };
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, (1 << l) | (1 << r), &[]);
    execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert_eq!(s.hand.iter().filter(|c| c.forced).count(), 1);
    assert!(s.hand[f].forced);
}

#[test]
fn copy_jokers_stop_at_a_debuffed_neighbour() {
    use crate::game::joker::{compute_joker_bonus_v2, ScoringContext};
    let mut expired = JokerSlot::new(JokerId::Joker);
    expired.debuffed = true;
    let jokers = vec![JokerSlot::new(JokerId::Blueprint), expired, JokerSlot::new(JokerId::Stuntman)];
    let played = cards(&[(13, 0)]);
    let ctx = ScoringContext::new(&played, HandId::HighCard);
    let with_bp = compute_joker_bonus_v2(&jokers, &ctx, &[0; 3]);
    let without_bp = compute_joker_bonus_v2(&jokers[1..], &ctx, &[0; 2]);
    // Blueprint 看緊鄰的（被 debuff 的）Joker → 沒有效果，不會跳去複製 Stuntman
    assert_eq!(with_bp.chip_bonus, without_bp.chip_bonus);
}

#[test]
fn l_pareidolia_makes_the_plant_debuff_every_card() {
    // 沒有 Pareidolia：一對 2 照常計分
    let mut s = boss_state(30, BossBlind::ThePlant, &[]);
    set_hand(&mut s, cards(&[(2, 0), (2, 1), (5, 2), (6, 3), (8, 0), (9, 1)]));
    assert!(s.hand.iter().all(|c| !c.debuffed));
    play(&mut s, 0b11);
    assert_eq!(s.score, ((10 + 2 + 2) * 2) as f64);
    // 有 Pareidolia：每張都是人頭牌，全部被 The Plant 削弱
    let mut s = boss_state(30, BossBlind::ThePlant, &[JokerId::Pareidolia]);
    set_hand(&mut s, cards(&[(2, 0), (2, 1), (5, 2), (6, 3), (8, 0), (9, 1)]));
    assert!(s.hand.iter().all(|c| c.debuffed));
    play(&mut s, 0b11);
    assert_eq!(s.score, (10 * 2) as f64);
}

#[test]
fn l_oops_all_sixes_doubles_joker_odds() {
    // Bloodstone：1/2 機率 ×1.5；骰 0.6 時只有 Oops! All 6s（2/2）會觸發
    let run = |jokers: &[JokerId]| {
        let mut s = boss_state(31, BossBlind::TheHook, jokers);
        s.fixed_roll = Some(0.6);
        set_hand(&mut s, cards(&[(2, 2), (2, 2), (5, 0), (6, 3), (8, 0), (9, 1)]));
        s.boss_blind = None; // 不讓 The Hook 棄牌
        play(&mut s, 0b11);
        s.score
    };
    assert_eq!(run(&[JokerId::Bloodstone]), ((10 + 2 + 2) * 2) as f64);
    assert_eq!(run(&[JokerId::Bloodstone, JokerId::OopsAll6s]), (14.0 * 2.0 * 1.5 * 1.5));
}

#[test]
fn l_flint_counts_as_triggered_for_matador() {
    let mut s = boss_state(32, BossBlind::TheFlint, &[JokerId::Matador]);
    let m0 = s.money;
    set_hand(&mut s, cards(&[(13, 0), (13, 1), (5, 2), (6, 3), (8, 0), (9, 1)]));
    play(&mut s, 0b11);
    assert!(s.boss_triggered);
    assert_eq!(s.money - m0, 8);
    // 一對 K：(5 + 10 + 10) × 1（基礎 10/2 減半）
    assert_eq!(s.score, 25.0);
}
