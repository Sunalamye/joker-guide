//! 引擎 0.10.0 測試：零配置遮罩、快速 EnvInfo、Brainstorm+Blueprint 鏈式複製、
//! 合法手牌排序（Photograph+Chad / +Mult 左於 Glass / ShootTheMoon 左於 Steel）、
//! 階段切換（Burglar / Perkeo / DNA）、RideTheBus / Obelisk / Blackboard / Bloodstone 規則。

use super::action_mask::{action_mask_from_state, write_action_mask_bool};
use super::info::{step_env_info, step_env_info_fast};
use super::joker_events::copy_target;
use super::play_best::{
    estimate_play_score, optimize_hand_order_for_mask, optimize_joker_order,
    optimize_joker_order_for_phase, smart_discard_best_mask, smart_play_best_mask, JokerPhase,
};
use super::state::{BoosterPackType, EnvState, PackSize};
use super::step::{execute_step_logic, open_pack, StepResult};
use crate::game::cards::{Card, Edition, Enhancement, Seal};
use crate::game::hand_types::HandId;
use crate::game::poker::PokerRules;
use crate::game::*;

fn assert_mask_parity(state: &EnvState, done: bool) {
    let f32_mask = action_mask_from_state(state, done);
    const M: usize = ACTION_MASK_SIZE as usize;
    let mut bool_mask = [false; M];
    write_action_mask_bool(state, done, &mut bool_mask);
    assert_eq!(f32_mask.data.len(), M);
    for i in 0..M {
        assert_eq!(
            bool_mask[i],
            f32_mask.data[i] > 0.5,
            "action mask mismatch at index {i} (stage={:?}, done={done})",
            state.stage
        );
    }
}

#[test]
fn write_action_mask_bool_matches_f32_across_all_stages() {
    let mut s = EnvState::new(101);
    assert_mask_parity(&s, false); // PreBlind
    assert_mask_parity(&s, true);  // done

    const SELECT_SMALL_SLOT: usize = ACTION_TYPE_COUNT as usize + HAND_SIZE * 2;
    let mut bmask = [false; ACTION_MASK_SIZE as usize];
    write_action_mask_bool(&s, false, &mut bmask);
    assert!(bmask[SELECT_SMALL_SLOT], "PreBlind with blind_type=None must enable Small slot");
    assert!(!bmask[SELECT_SMALL_SLOT + 1], "PreBlind with blind_type=None must disable Big slot");

    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.stage, Stage::Blind);
    assert_mask_parity(&s, false);

    // With selection pending
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b0011, &[]);
    assert_mask_parity(&s, false);

    // PostBlind
    s.stage = Stage::PostBlind;
    s.selected_mask = 0;
    assert_mask_parity(&s, false);

    // Shop
    execute_step_logic(&mut s, ACTION_TYPE_CASH_OUT, 0, &[]);
    assert_eq!(s.stage, Stage::Shop);
    assert_mask_parity(&s, false);

    // Shop with blind_type=None (upcoming_blind == Small while !in_pre_blind: kills action_mask && -> || mutant)
    s.stage = Stage::Shop;
    s.blind_type = None;
    assert_mask_parity(&s, false);
    write_action_mask_bool(&s, false, &mut bmask);
    assert!(!bmask[SELECT_SMALL_SLOT], "SELECT_BLIND Small slot must be false outside PreBlind");

    // OpenPack
    open_pack(&mut s, BoosterPackType::Arcana, PackSize::Normal);
    assert!(s.open_pack.is_some());
    assert_mask_parity(&s, false);
}

#[test]
fn step_env_info_fast_matches_full_and_skips_zero_weight_fields() {
    let mut s = EnvState::new(202);
    const SELECT_SMALL_SLOT: usize = ACTION_TYPE_COUNT as usize + HAND_SIZE * 2;
    let mut bmask = [false; ACTION_MASK_SIZE as usize];
    write_action_mask_bool(&s, false, &mut bmask);
    assert!(bmask[SELECT_SMALL_SLOT], "PreBlind with blind_type=None must enable Small slot");
    assert!(!bmask[SELECT_SMALL_SLOT + 1], "PreBlind with blind_type=None must disable Big slot");

    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    let r = StepResult {
        score_delta: 250,
        money_delta: 4,
        cards_played: 5,
        hand_type_id: HandId::Flush.to_index() as i32,
        joker_xmult_contrib: 0.75,
        ..Default::default()
    };
    let full = step_env_info(&s, &r, ACTION_TYPE_PLAY_BEST);
    let same = step_env_info_fast(&s, &r, ACTION_TYPE_PLAY_BEST, true, true);
    assert_eq!(full.flush_potential, same.flush_potential);
    assert_eq!(full.straight_potential, same.straight_potential);
    assert_eq!(full.pairs_potential, same.pairs_potential);
    assert_eq!(full.shop_quality_score, same.shop_quality_score);
    assert_eq!(full.best_shop_joker_cost, same.best_shop_joker_cost);
    assert_eq!(full.last_action_type, ACTION_TYPE_PLAY);
    assert_eq!(same.last_action_type, ACTION_TYPE_PLAY);

    // Shop stage: fast path with both flags false zeroes shaping potentials while preserving core metrics
    s.stage = Stage::Shop;
    s.refresh_shop();
    let full_shop = step_env_info(&s, &r, ACTION_TYPE_REROLL);
    let fast_shop = step_env_info_fast(&s, &r, ACTION_TYPE_REROLL, false, false);
    assert!(full_shop.best_shop_joker_cost > 0 || full_shop.shop_quality_score >= 0.0);
    assert_eq!(fast_shop.flush_potential, 0.0);
    assert_eq!(fast_shop.straight_potential, 0.0);
    assert_eq!(fast_shop.pairs_potential, 0.0);
    assert_eq!(fast_shop.shop_quality_score, 0.0);
    assert_eq!(fast_shop.best_shop_joker_cost, 0);
    assert_eq!(fast_shop.money, full_shop.money);
    assert_eq!(fast_shop.ante, full_shop.ante);
    assert_eq!(fast_shop.boss_blind_id, -1);
    assert_eq!(fast_shop.joker_xmult_contrib, full_shop.joker_xmult_contrib);
    assert_eq!(fast_shop.last_action_type, full_shop.last_action_type);
}

#[test]
fn brainstorm_and_blueprint_dual_copy_strongest_joker() {
    let mut s = EnvState::new(303);
    let mut green = JokerSlot::new(JokerId::GreenJoker);
    green.ab.mult = 20.0;
    let baron = JokerSlot::new(JokerId::Baron);
    let bp = JokerSlot::new(JokerId::Blueprint);
    let bs = JokerSlot::new(JokerId::Brainstorm);
    let cer = JokerSlot::new(JokerId::Ceremonial);
    s.jokers = vec![cer, green, bs, bp, baron];

    optimize_joker_order(&mut s);
    let ids: Vec<JokerId> = s.jokers.iter().map(|j| j.id).collect();
    assert_eq!(
        ids,
        vec![
            JokerId::Baron,
            JokerId::GreenJoker,
            JokerId::Blueprint,
            JokerId::Brainstorm,
            JokerId::Ceremonial,
        ]
    );
    // Both Blueprint (index 2) and Brainstorm (index 3) resolve to Baron (index 0)!
    assert_eq!(copy_target(&s, 2), Some(0));
    assert_eq!(copy_target(&s, 3), Some(0));

    // Amber Acorn (face_down) must prevent any reordering
    s.jokers.reverse();
    s.jokers[0].face_down = true;
    let before: Vec<JokerId> = s.jokers.iter().map(|j| j.id).collect();
    optimize_joker_order(&mut s);
    let after: Vec<JokerId> = s.jokers.iter().map(|j| j.id).collect();
    assert_eq!(before, after);
}

#[test]
fn hand_order_photograph_hanging_chad_places_face_card_leftmost() {
    let mut s = EnvState::new(404);
    s.stage = Stage::Blind;
    s.jokers = vec![
        JokerSlot::new(JokerId::Photograph),
        JokerSlot::new(JokerId::HangingChad),
    ];
    // Straight 10-J-Q-K-A where 10 is at index 0 and Glass King is at index 3
    let mut glass_k = Card::new(13, 0);
    glass_k.enhancement = Enhancement::Glass;
    s.hand = vec![
        Card::new(10, 1),
        Card::new(11, 2),
        Card::new(12, 3),
        glass_k,
        Card::new(1, 0),
    ];
    let mask = 0b11111u32;

    // Compare score without hand reordering vs with optimize_hand_order_for_mask
    let mut s_raw = s.clone();
    s_raw.selected_mask = mask;
    let r_raw = execute_step_logic(&mut s_raw, ACTION_TYPE_PLAY, 0, &[]);

    let mut s_opt = s.clone();
    let new_mask = optimize_hand_order_for_mask(&mut s_opt, mask);
    assert_eq!(new_mask, mask);
    assert_eq!(s_opt.hand[0].rank, 13, "Glass King must be moved to leftmost slot 0");
    assert_eq!(s_opt.hand[0].enhancement, Enhancement::Glass);
    s_opt.selected_mask = new_mask;
    let r_opt = execute_step_logic(&mut s_opt, ACTION_TYPE_PLAY, 0, &[]);

    assert!(
        r_opt.score_delta > r_raw.score_delta * 4,
        "Photograph+HangingChad on Glass King must massively outscore leading with 10 (opt={}, raw={})",
        r_opt.score_delta,
        r_raw.score_delta
    );
}

#[test]
fn hand_order_plus_mult_left_of_glass_and_shoot_moon_left_of_steel() {
    let mut s = EnvState::new(505);
    s.stage = Stage::Blind;
    s.jokers = vec![
        JokerSlot::new(JokerId::Splash),
        JokerSlot::new(JokerId::ShootTheMoon),
    ];
    let mut glass_a = Card::new(1, 0);
    glass_a.enhancement = Enhancement::Glass;
    let mut mult_5 = Card::new(5, 1);
    mult_5.enhancement = Enhancement::Mult;
    let mut steel_2 = Card::new(2, 2);
    steel_2.enhancement = Enhancement::Steel;
    let queen = Card::new(12, 3);

    // Slots 0,1 played (Glass before Mult); slots 2,3 held (Steel before Queen)
    s.hand = vec![glass_a, mult_5, steel_2, queen];
    let mask = 0b0011u32;

    let mut s_raw = s.clone();
    s_raw.selected_mask = mask;
    let r_raw = execute_step_logic(&mut s_raw, ACTION_TYPE_PLAY, 0, &[]);

    let mut s_opt = s.clone();
    let m2 = optimize_hand_order_for_mask(&mut s_opt, mask);
    assert_eq!(m2, mask);
    assert_eq!(s_opt.hand[0].enhancement, Enhancement::Mult, "+Mult card must move left of Glass");
    assert_eq!(s_opt.hand[1].enhancement, Enhancement::Glass);
    assert_eq!(s_opt.hand[2].rank, 12, "ShootTheMoon Queen must move left of Steel");
    assert_eq!(s_opt.hand[3].enhancement, Enhancement::Steel);

    s_opt.selected_mask = m2;
    let r_opt = execute_step_logic(&mut s_opt, ACTION_TYPE_PLAY, 0, &[]);
    assert!(
        r_opt.score_delta > r_raw.score_delta,
        "Optimal card ordering must strictly increase score (opt={}, raw={})",
        r_opt.score_delta,
        r_raw.score_delta
    );

    // Face-down guard: must not reorder when any card is face_down
    let mut s_fd = s.clone();
    s_fd.hand[0].face_down = true;
    optimize_hand_order_for_mask(&mut s_fd, mask);
    assert_eq!(s_fd.hand[0].enhancement, Enhancement::Glass);
}

#[test]
fn phase_switch_burglar_perkeo_dna_only_when_smart_enabled() {
    // 1. Burglar + Blueprint + Brainstorm on SELECT_BLIND
    let mut s_off = EnvState::new(601);
    s_off.smart_consumable_target = false;
    s_off.jokers = vec![
        JokerSlot::new(JokerId::Joker),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::Brainstorm),
        JokerSlot::new(JokerId::Burglar),
    ];
    let mut s_on = s_off.clone();
    s_on.smart_consumable_target = true;

    execute_step_logic(&mut s_off, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    execute_step_logic(&mut s_on, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    // s_off: Blueprint copies Brainstorm -> Joker (0 extra), only Burglar fires (+3 -> 7 hands)
    assert_eq!(s_off.plays_left, 7);
    // s_on: Burglar moved to slot 0, Blueprint+Brainstorm both copy Burglar (3 × +3 = +9 -> 13 hands!)
    assert_eq!(s_on.plays_left, 13);

    // 2. Perkeo + Blueprint + Brainstorm on NEXT_ROUND
    let mut sp = EnvState::new(602);
    sp.smart_consumable_target = true;
    sp.stage = Stage::Shop;
    sp.blind_type = Some(BlindType::Small);
    sp.consumables.add(Consumable::Tarot(TarotId::TheFool));
    sp.jokers = vec![
        JokerSlot::new(JokerId::Joker),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::Brainstorm),
        JokerSlot::new(JokerId::Perkeo),
    ];
    execute_step_logic(&mut sp, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    // 1 original + 3 negative copies from Perkeo + Blueprint + Brainstorm = 4!
    assert_eq!(sp.consumables.items().len(), 4);

    // 3. DNA + Blueprint on Hand 1 via PLAY_BEST
    let mut sd = EnvState::new(603);
    sd.smart_consumable_target = true;
    sd.stage = Stage::Blind;
    sd.blind_type = Some(BlindType::Small);
    sd.plays_left = 4;
    sd.hands_played_this_blind = 0;
    sd.jokers = vec![
        JokerSlot::new(JokerId::Baron),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::DNA),
    ];
    let mut red_steel_k = Card::new(13, 0);
    red_steel_k.enhancement = Enhancement::Steel;
    red_steel_k.seal = Seal::Red;
    sd.hand = vec![
        Card::new(2, 1),
        Card::new(2, 2),
        red_steel_k,
        Card::new(7, 3),
        Card::new(9, 1),
    ];
    execute_step_logic(&mut sd, ACTION_TYPE_PLAY_BEST, 0, &[]);
    // DNA + Blueprint must clone the Red-Seal Steel King TWICE!
    let cloned_kings = sd
        .hand
        .iter()
        .chain(sd.discarded.iter())
        .chain(sd.deck.iter())
        .filter(|c| c.rank == 13 && c.enhancement == Enhancement::Steel && c.seal == Seal::Red)
        .count();
    assert_eq!(cloned_kings, 3, "DNA + Blueprint should turn 1 Red-Seal Steel King into 3");

    // 4. Multi-card PLAY_BEST must NOT redirect Blueprint onto DNA
    let mut sd2 = EnvState::new(604);
    sd2.smart_consumable_target = true;
    sd2.stage = Stage::Blind;
    sd2.blind_type = Some(BlindType::Small);
    sd2.plays_left = 4;
    sd2.hands_played_this_blind = 0;
    sd2.jokers = vec![
        JokerSlot::new(JokerId::Cavendish),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::DNA),
    ];
    sd2.hand = vec![
        Card::new(10, 0),
        Card::new(10, 1),
        Card::new(4, 2),
        Card::new(7, 3),
    ];
    execute_step_logic(&mut sd2, ACTION_TYPE_PLAY_BEST, 0, &[]);
    // Blueprint stays left of Cavendish (not DNA) because 2 cards (Pair 10-10) were played
    let bp_i = sd2.jokers.iter().position(|j| j.id == JokerId::Blueprint).unwrap();
    assert_eq!(sd2.jokers[bp_i + 1].id, JokerId::Cavendish);

    // 5. DISCARD_BEST on first discard aims Blueprint at BurntJoker (upgrades hand by +2 levels)
    let mut sb = EnvState::new(605);
    sb.smart_consumable_target = true;
    sb.stage = Stage::Blind;
    sb.blind_type = Some(BlindType::Small);
    sb.discards_left = 3;
    sb.discards_used_this_blind = 0;
    sb.jokers = vec![
        JokerSlot::new(JokerId::Joker),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::BurntJoker),
    ];
    sb.hand = vec![
        Card::new(2, 0),
        Card::new(4, 1),
        Card::new(7, 2),
        Card::new(9, 3),
        Card::new(11, 0),
    ];
    let lvl_before = sb.hand_levels.get(HandId::HighCard.to_index());
    execute_step_logic(&mut sb, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    let lvl_after = sb.hand_levels.get(HandId::HighCard.to_index());
    assert_eq!(lvl_after, lvl_before + 2, "BurntJoker + Blueprint must upgrade discarded hand twice");
}

#[test]
fn ride_the_bus_avoids_resetting_mult_on_face_cards() {
    let mut s = EnvState::new(707);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.plays_left = 3;
    let mut bus = JokerSlot::new(JokerId::RideTheBus);
    bus.ab.mult = 20.0;
    s.jokers = vec![bus];
    s.hand = vec![
        Card::new(13, 0),
        Card::new(13, 1),
        Card::new(8, 2),
        Card::new(8, 3),
        Card::new(2, 0),
    ];
    execute_step_logic(&mut s, ACTION_TYPE_PLAY_BEST, 0, &[]);
    assert_eq!(
        s.jokers[0].ab.mult, 21.0,
        "PLAY_BEST must play non-face Pair (8-8) to preserve & grow RideTheBus"
    );
}

#[test]
fn obelisk_avoids_resetting_most_played_hand() {
    let mut s = EnvState::new(808);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.plays_left = 3;
    s.hand_type_counts[HandId::Pair.to_index()] = 12;
    let mut ob = JokerSlot::new(JokerId::Obelisk);
    ob.ab.x_mult = 3.0;
    s.jokers = vec![ob];
    // Pair is Lv.4 while TwoPair is Lv.1, but playing Pair would reset Obelisk to 1.0x!
    for _ in 0..3 {
        s.hand_levels.upgrade(HandId::Pair.to_index());
    }
    s.hand = vec![
        Card::new(10, 0),
        Card::new(10, 1),
        Card::new(9, 2),
        Card::new(9, 3),
        Card::new(2, 0),
    ];
    execute_step_logic(&mut s, ACTION_TYPE_PLAY_BEST, 0, &[]);
    assert!(
        (s.jokers[0].ab.x_mult - 3.2).abs() < 1e-6,
        "PLAY_BEST must play TwoPair instead of most-played Pair to grow Obelisk (got {})",
        s.jokers[0].ab.x_mult
    );
}

#[test]
fn blackboard_discards_red_suits_and_scores_black_suits_correctly() {
    let mut s = EnvState::new(909);
    s.stage = Stage::Blind;
    s.jokers = vec![JokerSlot::new(JokerId::Blackboard)];
    // Suits: 0=Spades(black), 1=Diamonds(red), 2=Hearts(red), 3=Clubs(black)
    s.hand = vec![
        Card::new(9, 0),  // Spade (keep)
        Card::new(7, 3),  // Club (keep)
        Card::new(10, 1), // Diamond (discard!)
        Card::new(10, 2), // Heart (discard!)
        Card::new(4, 0),  // Spade (keep)
    ];
    // Verify discard picks Diamonds & Hearts even though 10-10 is higher rank
    let dmask = smart_discard_best_mask(&s);
    assert_eq!((dmask >> 2) & 1, 1, "Blackboard must discard Diamond");
    assert_eq!((dmask >> 3) & 1, 1, "Blackboard must discard Heart");

    // Verify estimate_play_score recognizes playing both red cards leaves all Spades/Clubs -> 3x!
    let pr = PokerRules::default();
    let play_reds = (1u32 << 2) | (1u32 << 3); // leaves slots 0(Spade), 1(Club), 4(Spade)
    let play_blacks = (1u32 << 0) | (1u32 << 4); // leaves slots 1(Club), 2(Diamond), 3(Heart)
    let (sc_red_out, _) = estimate_play_score(&s, play_reds, &pr);
    let (sc_blk_out, _) = estimate_play_score(&s, play_blacks, &pr);
    assert!(
        sc_red_out > sc_blk_out * 2.5,
        "Playing all red cards out of hand must trigger Blackboard 3x (red_out={sc_red_out}, blk_out={sc_blk_out})"
    );
}

#[test]
fn bloodstone_estimates_hearts_suit_2_not_diamonds_suit_1() {
    let mut s = EnvState::new(1010);
    s.stage = Stage::Blind;
    s.jokers = vec![JokerSlot::new(JokerId::Bloodstone)];
    s.hand = vec![
        Card::new(10, 2), // Heart (suit 2)
        Card::new(10, 1), // Diamond (suit 1)
    ];
    let pr = PokerRules::default();
    let (sc_heart, _) = estimate_play_score(&s, 1u32 << 0, &pr);
    let (sc_diam, _) = estimate_play_score(&s, 1u32 << 1, &pr);
    assert!(
        sc_heart > sc_diam,
        "Bloodstone must boost Heart (suit 2), not Diamond (suit 1): heart={sc_heart}, diam={sc_diam}"
    );
}

#[test]
fn phase_switch_select_blind_moves_ceremonial_to_rightmost() {
    let mut s = EnvState::new(1111);
    s.smart_consumable_target = true;
    s.jokers = vec![
        JokerSlot::new(JokerId::Ceremonial),
        JokerSlot::new(JokerId::Baron),
    ];
    optimize_joker_order_for_phase(&mut s, JokerPhase::SelectBlind);
    assert_eq!(s.jokers.last().unwrap().id, JokerId::Ceremonial);
    assert_eq!(s.jokers[0].id, JokerId::Baron);
}

#[test]
fn endless_mode_step_cap_exceeds_standard_max_steps() {
    let mut s = EnvState::new(1212);
    s.endless_mode = true;
    s.stage = Stage::Shop;
    s.episode_step = MAX_STEPS;
    let r = execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert!(!r.done, "Endless mode must allow episode_step beyond MAX_STEPS (up to 4x)");
    assert_eq!(s.stage, Stage::PreBlind);
}
