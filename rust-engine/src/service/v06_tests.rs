//! 引擎 0.6 的測試：巨集動作 PLAY_BEST、觀測 power 與 jokerN.value

use rand::RngCore;

use super::action_mask::action_mask_from_state;
use super::info::step_env_info;
use super::observation::{power_features, power_ratio, write_compact_observation};
use super::state::EnvState;
use super::state_machine_audit::observe_edges;
use super::step::{execute_step_logic, play_best_mask};
use crate::game::obs_schema::{Kind, COMPACT_SIZE, SCHEMA};
use crate::game::*;

/// 比較兩個狀態：完整的緊湊觀測、分數、錢、牌堆與 RNG 接下來的值都一樣
fn same_state(a: &EnvState, b: &EnvState) -> bool {
    let (mut oa, mut ob) = (vec![0f32; COMPACT_SIZE], vec![0f32; COMPACT_SIZE]);
    write_compact_observation(a, &mut oa);
    write_compact_observation(b, &mut ob);
    let (mut ra, mut rb) = (a.rng.clone(), b.rng.clone());
    oa == ob
        && a.score == b.score
        && a.money == b.money
        && a.deck.len() == b.deck.len()
        && a.discarded.len() == b.discarded.len()
        && a.stage == b.stage
        && ra.next_u64() == rb.next_u64()
}

fn compact_field(s: &EnvState, name: &str) -> Vec<f32> {
    let mut c = vec![0f32; COMPACT_SIZE];
    write_compact_observation(s, &mut c);
    let mut o = 0;
    for f in SCHEMA {
        let w = if f.kind == Kind::Dense { f.width } else { 1 };
        if f.name == name {
            return c[o..o + w].to_vec();
        }
        o += w;
    }
    panic!("no field {name}");
}

#[test]
fn play_best_is_select_best_then_play() {
    let mut seen = 0usize;
    let mut legal_seen = 0usize;
    observe_edges(400, |before, t, aid, after| {
        let m = action_mask_from_state(before, false).data;
        let legal = m[ACTION_TYPE_PLAY_BEST as usize] > 0.5;
        // 遮罩：只有在 Blind 裡、還能出牌、而且有牌可打時才合法
        let want = before.stage == Stage::Blind
            && before.open_pack.is_none()
            && before.plays_left > 0
            && play_best_mask(before) != 0;
        assert_eq!(legal, want, "PLAY_BEST mask");
        if legal {
            legal_seen += 1;
        }
        if t != ACTION_TYPE_PLAY_BEST {
            return;
        }
        assert_eq!(aid, 0);
        seen += 1;
        let mut manual = before.clone();
        super::play_best::optimize_joker_order(&mut manual);
        let pm = play_best_mask(&manual);
        manual.selected_mask = super::play_best::optimize_hand_order_for_mask(&mut manual, pm);
        let r = execute_step_logic(&mut manual, ACTION_TYPE_PLAY, 0, &[]);
        assert!(same_state(after, &manual), "PLAY_BEST differs from SORT + SELECT(best) + PLAY");
        // EnvInfo 回報成 PLAY（獎勵照一般出牌算）
        assert_eq!(step_env_info(&manual, &r, ACTION_TYPE_PLAY_BEST).last_action_type, ACTION_TYPE_PLAY);
    });
    assert!(seen > 100 && legal_seen > seen, "PLAY_BEST seen {seen}, legal {legal_seen}");
}

#[test]
fn play_best_is_a_no_op_when_illegal() {
    // 不合法時跟一個沒效果的步驟一樣（步數照樣 +1）：拿 Blind 外的 PLAY 當對照
    let mut s = EnvState::new(7);
    s.stage = Stage::Shop;
    let mut noop = s.clone();
    execute_step_logic(&mut s, ACTION_TYPE_PLAY_BEST, 0, &[]);
    execute_step_logic(&mut noop, ACTION_TYPE_PLAY, 0, &[]);
    assert!(same_state(&s, &noop));
    // Blind 裡但沒有出牌次數
    let mut b = EnvState::new(8);
    execute_step_logic(&mut b, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(b.stage, Stage::Blind);
    b.plays_left = 0;
    let mut noop = b.clone();
    noop.selected_mask = 0;
    let sel = b.selected_mask;
    execute_step_logic(&mut b, ACTION_TYPE_PLAY_BEST, 0, &[]);
    execute_step_logic(&mut noop, ACTION_TYPE_PLAY, 0, &[]);
    noop.selected_mask = sel;
    assert!(same_state(&b, &noop));
    assert_eq!(b.selected_mask, sel); // 選牌不被改掉
    assert_eq!(action_mask_from_state(&b, false).data[ACTION_TYPE_PLAY_BEST as usize], 0.0);
}

#[test]
fn play_best_selects_the_best_scoring_cards() {
    let mut s = EnvState::new(9);
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    let m = play_best_mask(&s);
    assert_ne!(m, 0);
    let rules = JokerRules::from_jokers(&s.jokers);
    assert_eq!(m, crate::game::scoring::best_hand_scoring_mask(&s.hand, &rules) as u32);
    let plays = s.plays_left;
    let r = execute_step_logic(&mut s, ACTION_TYPE_PLAY_BEST, 0, &[]);
    assert!(r.score_delta > 0);
    assert_eq!(s.plays_left, plays - 1);
    assert_eq!(s.best_hand_score_blind, r.score_delta as f64);
}

#[test]
fn joker_value_shows_the_accumulated_ability() {
    let mut s = EnvState::new(3);
    let mut holo = JokerSlot::new(JokerId::Hologram);
    holo.ab.x_mult = 2.0;
    let mut runner = JokerSlot::new(JokerId::Runner);
    runner.ab.chips = 50.0;
    s.jokers = vec![holo, JokerSlot::new(JokerId::Joker), runner, JokerSlot::new(JokerId::Selzer)];
    assert_eq!(compact_field(&s, "joker0.value"), vec![0.0, 0.0, 0.5, 0.0]); // X2 → log2 / 2
    assert_eq!(compact_field(&s, "joker1.value"), vec![0.0, 0.2, 0.0, 0.0]); // +4 Mult / 20
    assert_eq!(compact_field(&s, "joker2.value"), vec![0.5, 0.0, 0.0, 0.0]); // +50 Chips / 100
    assert_eq!(compact_field(&s, "joker3.value"), vec![0.0, 0.0, 0.0, 0.4]); // 剩 10 次 / 25
    assert_eq!(compact_field(&s, "joker4.value"), vec![0.0; 4]); // 空格
    // Amber Acorn 翻面：數值也看不到
    s.jokers[0].face_down = true;
    assert_eq!(compact_field(&s, "joker0.value"), vec![0.0; 4]);
    // 夾在 ±4
    s.jokers[1].ab.mult = 1000.0;
    assert_eq!(compact_field(&s, "joker1.value")[1], 4.0);
}

#[test]
fn power_compares_the_best_recent_hand_with_the_targets() {
    let mut s = EnvState::new(4);
    assert_eq!(power_features(&s), [0.0; 4]); // 還沒出過牌
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.stage, Stage::Blind);
    let (next, boss) = s.power_targets();
    assert_eq!(next, s.required_score());
    assert_eq!(boss, (crate::game::blinds::ante_base_chips(1, s.stake.ante_scaling()) * s.visible_boss().map(|b| b.score_multiplier() as f64).unwrap_or(2.0)).floor());
    s.best_hand_score_blind = next;
    let p = power_features(&s);
    assert_eq!(p[0], 0.0); // 剛好等於目標
    assert!((p[1] - ((next / boss).log10() / 3.0) as f32).abs() < 1e-6);
    assert!((p[2] - ((next + 1.0).log10() / 10.0) as f32).abs() < 1e-6);
    assert_eq!(p[3], 1.0);
    // 取這個 Blind 與上一個的較大者；比例夾在 ±1
    s.best_hand_score_blind = 0.0;
    s.best_hand_score_prev = next * 1e9;
    assert_eq!(power_features(&s)[0], 1.0);
    s.best_hand_score_prev = next * 1e-9;
    assert_eq!(power_features(&s)[0], -1.0);
    // 寫在 ox_hand 後面
    assert_eq!(compact_field(&s, "power"), power_features(&s).to_vec());
}

#[test]
fn power_target_outside_a_blind_is_the_next_blind() {
    let mut s = EnvState::new(5);
    s.stage = Stage::Shop;
    s.blind_type = Some(BlindType::Small);
    let base = crate::game::blinds::ante_base_chips(s.ante_num(), s.stake.ante_scaling());
    assert_eq!(s.power_targets().0, (base * 1.5).floor()); // 下一關是 Big
    s.blind_type = Some(BlindType::Big);
    assert_eq!(s.power_targets().0, s.power_targets().1); // 下一關是 Boss
}

#[test]
fn entering_a_blind_carries_the_best_hand_to_prev() {
    let mut s = EnvState::new(6);
    s.best_hand_score_blind = 500.0;
    s.best_hand_score_prev = 100.0;
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!((s.best_hand_score_blind, s.best_hand_score_prev), (0.0, 500.0));
    // 沒出牌的 Blind 不蓋掉 prev
    s.stage = Stage::PreBlind;
    s.hand.clear();
    s.selected_mask = 0;
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!((s.best_hand_score_blind, s.best_hand_score_prev), (0.0, 500.0));
}

#[test]
fn power_ratio_and_odd_values() {
    assert_eq!(power_ratio(100.0, 100.0), 0.0);
    assert_eq!(power_ratio(1000.0, 1.0), 1.0);
    assert!((power_ratio(10.0, 100.0) + 1.0 / 3.0).abs() < 1e-7);
    // 目標不是有限正數：0
    for t in [0.0, -5.0, f64::INFINITY, f64::NAN] {
        assert_eq!(power_ratio(100.0, t), 0.0, "{t}");
    }
    // 最佳單手是無限大（無盡模式）：當成沒有資料
    let mut s = EnvState::new(11);
    s.best_hand_score_prev = f64::INFINITY;
    assert_eq!(power_features(&s), [0.0; 4]);
    // x_mult ≤ 0 不會發生；真的發生時夾成 −4
    let mut j = JokerSlot::new(JokerId::Hologram);
    j.ab.x_mult = 0.0;
    s.jokers = vec![j];
    assert_eq!(compact_field(&s, "joker0.value")[2], -4.0);
    s.jokers[0].ab.x_mult = -1.0;
    assert_eq!(compact_field(&s, "joker0.value")[2], -4.0);
}

#[test]
fn power_targets_follow_the_plasma_deck() {
    let mut s = EnvState::new(12);
    s.deck_type = crate::game::DeckType::Plasma;
    s.stage = Stage::Shop;
    s.blind_type = Some(BlindType::Small);
    let base = crate::game::blinds::ante_base_chips(s.ante_num(), s.stake.ante_scaling());
    let boss_mult = s.visible_boss().map(|b| b.score_multiplier() as f64).unwrap_or(2.0);
    assert_eq!(s.power_targets(), ((base * 1.5 * 2.0).floor(), (base * boss_mult * 2.0).floor()));
    // Blind 裡就是現在這關的目標（required_score 也乘 2）
    execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.stage, Stage::Blind);
    assert_eq!(s.power_targets().0, s.required_score());
    assert_eq!(s.required_score(), (base * 1.5 * 2.0).floor());
}

/// Codex #48：打過 Boss 之後的結算與商店，下一關是下一個 Ante 的 Small Blind
#[test]
fn power_target_after_a_boss_is_the_next_antes_small_blind() {
    let mut s = EnvState::new(13);
    s.stage = Stage::Shop;
    s.blind_type = Some(BlindType::Boss);
    s.boss_blind = Some(crate::game::BossBlind::TheWall);
    let a = s.ante_num();
    let next = crate::game::blinds::ante_base_chips(a + 1, s.stake.ante_scaling());
    assert_eq!(s.power_targets(), (next.floor(), (next * 2.0).floor())); // 不是打過的 The Wall ×4
    s.stage = Stage::PostBlind;
    assert_eq!(s.power_targets(), (next.floor(), (next * 2.0).floor()));
    s.deck_type = crate::game::DeckType::Plasma;
    assert_eq!(s.power_targets(), ((next * 2.0).floor(), (next * 4.0).floor()));
    // 走一次 NEXT_ROUND：真的變成下一個 Ante，選 Blind 畫面的下一關目標跟商店裡算的一樣
    s.deck_type = crate::game::DeckType::Red;
    s.stage = Stage::Shop;
    let before = s.power_targets().0;
    execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert_eq!(s.stage, Stage::PreBlind);
    assert_eq!(s.ante_num(), a + 1);
    assert_eq!(s.power_targets().0, before);
}
