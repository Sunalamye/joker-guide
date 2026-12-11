//! 遊戲核心狀態機（Step 執行引擎）
//!
//! 從 `main.rs` 抽離為獨立公開模組，負責單步狀態轉換、Boss 規則約束、
//! 牌庫守恆抽牌、小丑事件觸發與自毀清理，並支援單元測試與異變測試直接驗證。

use rand::seq::SliceRandom;
use rand::Rng;

use super::action_mask::{consumable_usable_in_blind, consumable_usable_in_shop};
use super::scoring::{build_held_hand, build_selected_hand};
use super::state::EnvState;
use crate::game::{
    joker_def::JokerState, score_hand, score_hand_with_rules, trigger_joker_slot_events, BlindType,
    BossBlind, Card, Consumable, DeckType, Edition, Enhancement, GameEnd, GameEvent, JokerId,
    JokerRules, JokerSlot, PackContents, PackItem, PlanetId, Seal, SpectralId, Stage, Tag, TagId,
    TarotId, TriggerContext, VoucherId, ACTION_TYPE_BUY_JOKER, ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_CASH_OUT, ACTION_TYPE_DISCARD, ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PLAY, ACTION_TYPE_REROLL, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_JOKER, ACTION_TYPE_SKIP_BLIND, ACTION_TYPE_USE_CONSUMABLE, HAND_SIZE,
    MAX_SELECTED, MAX_STEPS,
};

/// 計算手牌的潛力指標（用於棄牌獎勵）
/// 返回 (flush_potential, straight_potential, pairs_potential)
pub fn calculate_hand_potential(hand: &[Card]) -> (f32, f32, f32) {
    if hand.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let mut suit_counts = [0u8; 4];
    for card in hand {
        if (card.suit as usize) < 4 {
            suit_counts[card.suit as usize] += 1;
        }
    }
    let max_suit = *suit_counts.iter().max().unwrap_or(&0) as f32;
    let flush_potential = (max_suit / 5.0).min(1.0);

    let mut ranks: Vec<u8> = hand.iter().map(|c| c.rank).collect();
    ranks.sort_unstable();
    ranks.dedup();

    let mut max_consecutive = 1u8;
    let mut current = 1u8;
    for i in 1..ranks.len() {
        if ranks[i] == ranks[i - 1] + 1 {
            current += 1;
            max_consecutive = max_consecutive.max(current);
        } else {
            current = 1;
        }
    }
    if ranks.contains(&1) && ranks.contains(&13) {
        let mut high_run = 1u8; // Ace high
        for r in (10u8..=13).rev() {
            if ranks.contains(&r) {
                high_run += 1;
            } else {
                break;
            }
        }
        max_consecutive = max_consecutive.max(high_run);
    }
    let straight_potential = (max_consecutive as f32 / 5.0).min(1.0);

    let mut rank_counts = [0u8; 14];
    for card in hand {
        if (card.rank as usize) < 14 {
            rank_counts[card.rank as usize] += 1;
        }
    }
    let max_rank = *rank_counts.iter().max().unwrap_or(&0) as f32;
    let pairs_potential = (max_rank / 4.0).min(1.0);

    (flush_potential, straight_potential, pairs_potential)
}

/// 計算當前手牌／已選牌在規則下的牌型 ID（有選牌時為選中牌型，否則為整手最佳）
pub fn evaluate_active_hand_type(state: &EnvState) -> i32 {
    if state.hand.is_empty() {
        return -1;
    }
    let rules = JokerRules::from_jokers(&state.jokers);
    let selected = build_selected_hand(&state.hand, state.selected_mask);
    if !selected.is_empty() {
        return score_hand_with_rules(&selected, &rules).id.to_index() as i32;
    }
    let rules = JokerRules::from_jokers(&state.jokers);
    state.best_hand_type_cached(&rules).to_index() as i32
}

/// 與 `evaluate_active_hand_type` 完全相同，但整手最佳牌型走 &mut 快取（step 熱路徑用）
fn evaluate_active_hand_type_memo(state: &mut EnvState) -> i32 {
    if state.hand.is_empty() {
        return -1;
    }
    let selected = build_selected_hand(&state.hand, state.selected_mask);
    if !selected.is_empty() {
        let rules = JokerRules::from_jokers(&state.jokers);
        return score_hand_with_rules(&selected, &rules).id.to_index() as i32;
    }
    evaluate_best_hand_type(state)
}

/// 整手最佳牌型（忽略選牌）。SELECT 與 DISCARD 回報給 Python 的 hand_type 都用這個量，
/// 讓 reward 的「棄牌前 vs 棄牌後」比較的是同一種東西（P10：原本 SELECT 回報選中牌型，
/// DISCARD 回報整手最佳，棄 1 張爛牌就被當成牌型改善）
pub fn evaluate_best_hand_type(state: &mut EnvState) -> i32 {
    if state.hand.is_empty() {
        return -1;
    }
    let rules = JokerRules::from_jokers(&state.jokers);
    state.best_hand_type_memo(&rules).to_index() as i32
}

/// 清除所有已自毀或被摧毀（`enabled == false`）的小丑，防止殭屍槽位佔位與屍體賣錢
pub fn purge_destroyed_jokers(state: &mut EnvState) {
    state.jokers.retain(|j| j.enabled);
}

/// Step 邏輯執行結果
#[derive(Clone, Debug)]
pub struct StepResult {
    pub done: bool,
    pub action_cost: i64,
    pub blind_cleared: bool,
    pub cards_played: i32,
    pub cards_discarded: i32,
    pub hand_type_id: i32,
    pub joker_chip_contrib: f32,
    pub joker_mult_contrib: f32,
    pub joker_xmult_contrib: f32,
    pub score_delta: i64,
    pub money_delta: i64,
}

impl Default for StepResult {
    fn default() -> Self {
        Self {
            done: false,
            action_cost: 0,
            blind_cleared: false,
            cards_played: 0,
            cards_discarded: 0,
            hand_type_id: -1,
            joker_chip_contrib: 0.0,
            joker_mult_contrib: 0.0,
            joker_xmult_contrib: 0.0,
            score_delta: 0,
            money_delta: 0,
        }
    }
}

/// 執行完整的 Step 狀態轉移邏輯
pub fn execute_step_logic(
    state: &mut EnvState,
    action_type: i32,
    action_id: u32,
    _params: &[i32],
) -> StepResult {
    let mut result = StepResult::default();

    // HSM-2: 每步開頭重置單步事件閂鎖，防止跨步黏滯污染 EnvInfo
    state.clear_step_latches();
    state.sync_consumable_capacity();

    let score_before = state.score;
    let money_before = state.money;

    match state.stage {
        Stage::PreBlind => match action_type {
            ACTION_TYPE_SELECT_BLIND => {
                execute_select_blind_logic(state);
            }
            ACTION_TYPE_SKIP_BLIND => {
                if state.skip_blind().is_some() {
                    state.blinds_skipped += 1;

                    let trigger_ctx = TriggerContext {
                        rng_value: state.rng.gen(),
                        ..Default::default()
                    };
                    let trigger_result = trigger_joker_slot_events(
                        GameEvent::BlindSkipped,
                        &mut state.jokers,
                        &trigger_ctx,
                    );

                    for _ in 0..trigger_result.tarot_to_create {
                        if !state.consumables.is_full() {
                            let all_tarots = TarotId::all();
                            let idx = state.rng.gen_range(0..all_tarots.len());
                            state.consumables.add(Consumable::Tarot(all_tarots[idx]));
                        }
                    }

                    for _ in 0..trigger_result.planet_to_create {
                        if !state.consumables.is_full() {
                            let all_planets = PlanetId::all();
                            let idx = state.rng.gen_range(0..all_planets.len());
                            state.consumables.add(Consumable::Planet(all_planets[idx]));
                        }
                    }
                    purge_destroyed_jokers(state);
                }
            }
            _ => {}
        },

        Stage::Blind => {
            execute_blind_stage_logic(state, action_type, action_id, &mut result);
        }

        Stage::PostBlind => {
            execute_post_blind_logic(state, action_type, &mut result);
        }

        Stage::Shop => {
            execute_shop_logic(state, action_type, action_id, &mut result);
        }

        Stage::End(_) => {
            result.done = true;
        }
    }

    purge_destroyed_jokers(state);
    // HSM-10: 維持「agent 看得到的就是全部」不變式
    state.enforce_observable_capacity();

    // HSM-11: 死鎖偵測 —— Blind 階段若沒有任何合法 action_type（手牌與牌庫皆空、無可用消耗品），
    // agent 只能送出 no-op 直到 MAX_STEPS；直接判定失敗結束本局
    if !result.done && state.stage == Stage::Blind && !has_any_legal_action_type(state) {
        state.selected_mask = 0;
        state.stage = Stage::End(GameEnd::Lose);
        result.done = true;
    }

    state.episode_step += 1;
    if !result.done && state.episode_step >= MAX_STEPS {
        state.stage = Stage::End(GameEnd::Lose);
        result.done = true;
    }

    result.score_delta = state.score - score_before;
    result.money_delta = state.money - money_before;

    result
}

/// 是否存在任何合法的 action_type（與 action mask 前 ACTION_TYPE_COUNT 位一致）
pub fn has_any_legal_action_type(state: &EnvState) -> bool {
    let mask = super::action_mask::action_mask_from_state(state, false);
    mask.data[..crate::game::ACTION_TYPE_COUNT as usize]
        .iter()
        .any(|&v| v > 0.5)
}

fn execute_select_blind_logic(state: &mut EnvState) {
    let next_blind = state.next_blind();
    state.blind_type = Some(next_blind);
    state.stage = Stage::Blind;

    if next_blind == BlindType::Boss {
        // HSM-9: 啟用本 Ante 開始時已揭示的 Boss
        state.select_random_boss();
    } else {
        state.boss_blind = None;
    }

    let deck_cfg = crate::game::DeckConfig::from_deck_type(state.deck_type);
    let stake_cfg = crate::game::StakeConfig::from_stake(state.stake);
    let base_plays = (deck_cfg.plays_per_blind
        + stake_cfg.hand_modifier
        + state.voucher_effects.extra_hands)
        .max(1);
    let mut plays = base_plays;
    let mut discards = (deck_cfg.discards_per_blind
        + stake_cfg.discard_modifier
        + state.voucher_effects.extra_discards)
        .max(0);

    let drunkard_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::Drunkard)
        .count() as i32;
    discards += drunkard_count;

    let troubadour_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::Troubadour)
        .count() as i32;
    plays = (plays - troubadour_count).max(1);

    // The Needle（遊戲的 set_blind，在 Joker 的「設定 Blind」效果之前）：只留 1 手；Burglar 的 +3 之後才加
    if next_blind == BlindType::Boss && state.boss_blind == Some(BossBlind::TheNeedle) {
        state.boss_hands_sub = plays - 1;
        plays = 1;
    }

    let burglar_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::Burglar)
        .count() as i32;
    if burglar_count > 0 {
        plays += 3 * burglar_count;
        discards = 0;
    }

    state.plays_left = plays;
    state.discards_left = discards;
    state.score = 0;
    state.played_hand_types.clear();
    state.first_hand_type = None;
    state.discards_used_this_blind = 0;
    state.hands_played_this_blind = 0;
    state.boss_disabled = false;
    state.boss_triggered = false;
    state.boss_discards_sub = 0;
    if !(next_blind == BlindType::Boss && state.boss_blind == Some(BossBlind::TheNeedle)) {
        state.boss_hands_sub = 0;
    }

    for joker in &mut state.jokers {
        if joker.is_active() && joker.id == JokerId::Hit_The_Road {
            if let JokerState::Accumulator { x_mult, .. } = &mut joker.state {
                *x_mult = 1.0;
            }
        }
    }

    let marble_joker_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::MarbleJoker)
        .count();
    if marble_joker_count > 0 {
        let stones: Vec<Card> = (0..marble_joker_count)
            .map(|_| {
                let mut c = Card::new(1, 0);
                c.enhancement = Enhancement::Stone;
                c
            })
            .collect();
        state.add_cards_to_deck(stones);
    }

    let riff_raff_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::RiffRaff)
        .count();
    if riff_raff_count > 0 {
        let common_jokers: Vec<JokerId> = JokerId::all_shop_eligible()
            .into_iter()
            .filter(|j| j.rarity() == 1)
            .collect();
        let effective_slots = state.effective_joker_slot_limit();
        for _ in 0..riff_raff_count {
            for _ in 0..2 {
                if state.jokers.len() < effective_slots && !common_jokers.is_empty() {
                    let idx = state.rng.gen_range(0..common_jokers.len());
                    state.jokers.push(JokerSlot::new(common_jokers[idx]));
                }
            }
        }
    }

    let ancient_suit: u8 = state.rng.gen_range(0..4);
    state.update_jokers(JokerId::AncientJoker, |j| j.set_ancient_suit(ancient_suit));

    let castle_suit: u8 = state.rng.gen_range(0..4);
    state.update_jokers(JokerId::Castle, |j| j.set_castle_suit(castle_suit));

    let idol_rank: u8 = state.rng.gen_range(1..=13);
    let idol_suit: u8 = state.rng.gen_range(0..4);
    state.update_jokers(JokerId::TheIdol, |j| j.set_idol_target(idol_rank, idol_suit));

    state.update_jokers(JokerId::ChaosTheClown, |j| j.reset_chaos_free_reroll());
    state.update_jokers(JokerId::GreenJoker, |j| j.reset_green_joker());

    // Ceremonial: 銷毀緊鄰右側非 Eternal 小丑，2x sell_value 寫入統一 JokerState::Accumulator.mult
    let mut ceremonial_idx = 0usize;
    while ceremonial_idx < state.jokers.len() {
        if state.jokers[ceremonial_idx].enabled
            && state.jokers[ceremonial_idx].id == JokerId::Ceremonial
            && ceremonial_idx + 1 < state.jokers.len()
            && !state.jokers[ceremonial_idx + 1].is_eternal
        {
            let victim = state.jokers.remove(ceremonial_idx + 1);
            state.jokers[ceremonial_idx]
                .state
                .add_mult((victim.sell_value * 2) as i32);
        }
        ceremonial_idx += 1;
    }

    let is_small_or_big_blind = next_blind == BlindType::Small || next_blind == BlindType::Big;
    let is_boss_blind = next_blind == BlindType::Boss;
    let trigger_ctx = TriggerContext {
        rng_value: state.rng.gen(),
        is_boss_blind,
        is_small_or_big_blind,
        ..Default::default()
    };
    let trigger_result =
        trigger_joker_slot_events(GameEvent::BlindSelected, &mut state.jokers, &trigger_ctx);

    // Chicot：Boss 一設定就被停用（下面 set_blind 的效果都不會發生）
    let chicot_disables = trigger_result.disable_boss_blind && is_boss_blind;

    let mut jokers_destroyed_by_madness = 0i32;
    for _ in 0..trigger_result.madness_destroys {
        let targets: Vec<usize> = state
            .jokers
            .iter()
            .enumerate()
            .filter(|(_, j)| j.enabled && !j.is_eternal && j.id != JokerId::Madness)
            .map(|(i, _)| i)
            .collect();
        if !targets.is_empty() {
            let target_idx = targets[state.rng.gen_range(0..targets.len())];
            state.jokers.remove(target_idx);
            jokers_destroyed_by_madness += 1;
        }
    }
    let total_madness_stacks = trigger_result.madness_destroys.max(jokers_destroyed_by_madness);
    if total_madness_stacks > 0 {
        state.update_jokers(JokerId::Madness, |j| {
            j.update_madness_on_joker_destroyed(total_madness_stacks);
        });
    }

    state.deal();

    let certificate_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::Certificate)
        .count();
    for _ in 0..certificate_count {
        let rank = state.rng.gen_range(1..=13) as u8;
        let suit = state.rng.gen_range(0..4) as u8;
        let seal = match state.rng.gen_range(0..4) {
            0 => Seal::Gold,
            1 => Seal::Red,
            2 => Seal::Blue,
            _ => Seal::Purple,
        };
        let mut card = Card::new(rank, suit);
        card.seal = seal;
        // HSM-10: 手牌已滿時放入牌庫（避免超出觀測的第 9 張手牌）
        if state.hand.len() < HAND_SIZE {
            state.hand.push(card);
        } else {
            state.add_cards_to_deck(vec![card]);
        }
        state.update_jokers(JokerId::Hologram, |j| j.update_hologram_on_card_added(1));
    }

    apply_boss_blind_start_effects(state);
    if chicot_disables {
        state.disable_boss();
    }
}

/// 遊戲的 set_blind 加上第一次抽牌：The Water / The Needle 拿走棄牌與出牌、Amber Acorn 翻面洗亂 Joker、
/// 計算 debuff、第一手牌的翻面（Wheel / House / Mark），最後是 Cerulean Bell / Crimson Heart 的「抽完牌」效果。
/// 被 Chicot 停用時（boss_disabled）什麼都不做；停用前已發生的效果由 disable_boss 還原
pub fn apply_boss_blind_start_effects(state: &mut EnvState) {
    // set_blind 時所有 Blind 都 prepped（Crimson Heart 第一手就換 debuff），The Fish 例外
    state.boss_prepped = state.active_boss() != Some(BossBlind::TheFish);
    match state.active_boss() {
        Some(BossBlind::TheWater) => {
            state.boss_discards_sub = state.discards_left;
            state.discards_left = 0;
        }
        Some(BossBlind::Amber) if !state.jokers.is_empty() => {
            for j in &mut state.jokers {
                j.face_down = true;
            }
            state.jokers.shuffle(&mut state.rng);
        }
        _ => {}
    }
    state.refresh_card_debuffs();
    // 第一手牌：deal() 已把牌放到手上，這裡套用「抽到時維持面朝下」
    let hand_len = state.hand.len();
    let drawn: Vec<Card> = state.hand.drain(..).collect();
    let deck_tail = std::mem::take(&mut state.deck);
    state.deck = drawn.into_iter().rev().collect();
    state.draw_to_hand(hand_len);
    let mut rest = deck_tail;
    rest.extend(std::mem::take(&mut state.deck));
    state.deck = rest;
}

fn execute_blind_stage_logic(
    state: &mut EnvState,
    action_type: i32,
    action_id: u32,
    result: &mut StepResult,
) {
    state.sanitize_selection_mask();

    match action_type {
        ACTION_TYPE_SELECT => {
            // HSM-17: 已有選牌時 SELECT 不合法（與 action mask 一致），引擎端同樣拒絕
            if state.selected_mask != 0 {
                result.hand_type_id = evaluate_best_hand_type(state);
                return;
            }
            // HSM-12: 8 個獨立的二元選牌動作頭無法用 mask 表達「最多 5 張」，
            // 超過 5 張時保留索引最小的 5 張，而非靜默 no-op（原行為約 10% 的 SELECT 被浪費）
            // 形式驗證：game::rules::proofs::k1_clamp_selection_is_sound
            let mask = crate::game::rules::clamp_selection(action_id, state.hand.len());
            if mask != 0 {
                // Cerulean Bell：被強制的牌一定在選取裡
                state.selected_mask = state.apply_forced_selection(mask);
            }
            result.hand_type_id = evaluate_best_hand_type(state);
        }

        ACTION_TYPE_PLAY => {
            if state.plays_left > 0 && state.selected_mask > 0 {
                let mut play_mask = state.selected_mask;
                if build_selected_hand(&state.hand, play_mask).is_empty() {
                    state.selected_mask = 0;
                    return;
                }
                // ---- 遊戲的 press_play：打出的牌翻開並記為「本 Ante 打過」，然後觸發 Boss ----
                for (idx, card) in state.hand.iter_mut().enumerate() {
                    if ((play_mask >> idx) & 1) == 1 {
                        card.face_down = false;
                        card.played_this_ante = true;
                    }
                }
                match state.active_boss() {
                    Some(BossBlind::TheHook) => {
                        // 從留在手上的牌隨機棄 2 張；會觸發棄牌類 Joker 與紫色封印
                        let held_idx: Vec<usize> =
                            (0..state.hand.len()).filter(|i| ((play_mask >> i) & 1) == 0).collect();
                        let mut picks = Vec::new();
                        let mut pool = held_idx;
                        for _ in 0..2 {
                            if pool.is_empty() {
                                break;
                            }
                            let k = state.rng.gen_range(0..pool.len());
                            picks.push(pool.remove(k));
                        }
                        picks.sort_unstable_by(|a, b| b.cmp(a));
                        let mut hooked = Vec::new();
                        for i in picks {
                            let mut card = state.hand.remove(i);
                            card.face_down = false;
                            card.forced = false;
                            hooked.push(card);
                            state.discarded.push(card);
                            let low = play_mask & ((1u32 << i) - 1);
                            play_mask = low | ((play_mask >> (i + 1)) << i);
                        }
                        state.selected_mask = play_mask;
                        hooked.reverse();
                        run_discard_effects(state, &hooked);
                    }
                    Some(BossBlind::TheTooth) => {
                        // 每打出一張 -$1（可以變負）
                        state.money -= play_mask.count_ones() as i64;
                    }
                    Some(BossBlind::TheFish) => state.boss_prepped = true,
                    Some(BossBlind::Crimson) if !state.jokers.is_empty() => state.boss_prepped = true,
                    _ => {}
                }
                state.boss_triggered = false;
                let selected = build_selected_hand(&state.hand, play_mask);
                let held_hand = build_held_hand(&state.hand, play_mask);
                let selected_count = selected.len();
                result.cards_played = selected_count as i32;


                let rules = JokerRules::from_jokers(&state.jokers);
                let preview_hand_id = score_hand_with_rules(&selected, &rules).id;
                let hand_type_idx = preview_hand_id.to_index();
                result.hand_type_id = hand_type_idx as i32;

                // ---- 遊戲的 debuff_hand（計分前）----
                // Royal Flush 在遊戲裡就是 Straight Flush
                let game_hand = |h: usize| if h == 9 { 8 } else { h };
                let boss_now = state.active_boss();
                let psychic_violated = boss_now.map(|b| b.requires_five_cards() && selected_count < 5).unwrap_or(false);
                let eye_violated = boss_now == Some(BossBlind::TheEye)
                    && state.played_hand_types.iter().any(|&h| game_hand(h) == game_hand(hand_type_idx));
                let mouth_violated = boss_now == Some(BossBlind::TheMouth)
                    && state.first_hand_type.map(|h| game_hand(h) != game_hand(hand_type_idx)).unwrap_or(false);
                let violated_boss_rule = psychic_violated || eye_violated || mouth_violated;
                if violated_boss_rule {
                    state.boss_triggered = true;
                } else {
                    match boss_now {
                        // The Arm：牌型等級 > 1 時降 1 級，再用降過的等級計分
                        Some(BossBlind::TheArm) if state.hand_levels.get(hand_type_idx) > 1 => {
                            state.hand_levels.downgrade(hand_type_idx);
                            state.boss_triggered = true;
                        }
                        // The Ox：打出目標牌型時金錢歸 0
                        Some(BossBlind::TheOx) if game_hand(hand_type_idx) == state.ox_hand => {
                            state.money = 0;
                            state.boss_triggered = true;
                        }
                        // The Flint 在計分時減半基礎值，也算觸發
                        Some(BossBlind::TheFlint) => state.boss_triggered = true,
                        _ => {}
                    }
                }

                let enhanced_cards_in_deck = state
                    .deck
                    .iter()
                    .chain(state.hand.iter())
                    .chain(state.discarded.iter())
                    .filter(|c| c.enhancement != Enhancement::None)
                    .count() as i32;
                let is_first_hand = state.hands_played_this_blind == 0;
                let is_final_hand = state.plays_left == 1;
                let selzer_charges = state
                    .jokers
                    .iter()
                    .find(|j| j.is_active() && j.id == JokerId::Selzer)
                    .map(|j| j.get_selzer_charges())
                    .unwrap_or(0);

                let score_result = if violated_boss_rule {
                    let matador_money = state
                        .jokers
                        .iter()
                        .filter(|j| j.is_active() && j.id == JokerId::Matador)
                        .count() as i64
                        * 8;
                    super::scoring::CardScoreResult {
                        score: 0,
                        hand_id: preview_hand_id,
                        money_gained: matador_money,
                        glass_to_break: Vec::new(),
                        selzer_charges_used: 0,
                        lucky_triggers: 0,
                        joker_chip_contrib: 0.0,
                        joker_mult_contrib: 0.0,
                        joker_xmult_contrib: 0.0,
                    }
                } else {
                    // 計分前先成長的 Joker（遊戲裡同一手就吃到加成）
                    if matches!(preview_hand_id, crate::game::HandId::Straight | crate::game::HandId::StraightFlush | crate::game::HandId::RoyalFlush) {
                        state.update_jokers(JokerId::Runner, |j| j.state.add_chips(15));
                    }
                    if selected_count == 4 {
                        state.update_jokers(JokerId::Square, |j| j.state.add_chips(4));
                    }
                    let full_deck = || state.deck.iter().chain(state.hand.iter()).chain(state.discarded.iter());
                    let ext = super::scoring::ExtendedScoreEnv {
                        money_held: state.money,
                        deck_size: state.deck.len() as i32,
                        stone_cards_in_deck: full_deck().filter(|c| c.enhancement == Enhancement::Stone).count() as i32,
                        boss_ability_triggered: state.boss_triggered,
                        full_deck_size: full_deck().count() as i32,
                        steel_cards_in_full_deck: full_deck().filter(|c| c.enhancement == Enhancement::Steel).count() as i32,
                        tarots_used_this_run: state.tarots_used_this_run,
                        hand_type_times_played_run: state.hand_type_counts[hand_type_idx] + 1,
                        hand_type_already_played_round: state.played_hand_types.contains(&hand_type_idx),
                    };
                    let jokers_clone = state.jokers.clone();
                    let hand_levels_clone = state.hand_levels.clone();
                    super::scoring::calculate_play_score_ext(
                        &selected,
                        &held_hand,
                        &jokers_clone,
                        state.active_boss(),
                        state.discards_left,
                        state.rerolls_this_run,
                        state.blinds_skipped,
                        state.effective_joker_slot_limit(),
                        enhanced_cards_in_deck,
                        is_first_hand,
                        is_final_hand,
                        selzer_charges,
                        &hand_levels_clone,
                        state.deck_type.uses_plasma_scoring(),
                        state.voucher_effects.observatory_x_mult,
                        state.planet_used_hand_types,
                        ext,
                        &mut state.rng,
                    )
                };

                result.joker_chip_contrib = score_result.joker_chip_contrib;
                result.joker_mult_contrib = score_result.joker_mult_contrib;
                result.joker_xmult_contrib = score_result.joker_xmult_contrib;

                state.played_hand_types.push(hand_type_idx);
                if state.first_hand_type.is_none() && !psychic_violated {
                    state.first_hand_type = Some(hand_type_idx);
                }

                state.hand_type_counts[hand_type_idx] += 1;
                let max_count = *state.hand_type_counts.iter().max().unwrap_or(&0);
                let is_most_played =
                    max_count > 0 && state.hand_type_counts[hand_type_idx] == max_count;

                state.score += score_result.score;
                state.plays_left -= 1;
                state.hands_played_this_blind += 1;
                state.money += score_result.money_gained;

                if !violated_boss_rule {
                    if score_result.selzer_charges_used > 0 {
                        for joker in &mut state.jokers {
                            if joker.is_active() && joker.id == JokerId::Selzer {
                                if joker.use_selzer_charges(score_result.selzer_charges_used) {
                                    joker.enabled = false;
                                }
                                break;
                            }
                        }
                    }

                    if score_result.lucky_triggers > 0 {
                        state.update_jokers(JokerId::Lucky_Cat, |j| {
                            j.update_lucky_cat_on_trigger(score_result.lucky_triggers);
                        });
                    }

                    let space_joker_count = state
                        .jokers
                        .iter()
                        .filter(|j| j.is_active() && j.id == JokerId::SpaceJoker)
                        .count();
                    for _ in 0..space_joker_count {
                        if state.rng.gen_range(0..4) == 0 {
                            state.hand_levels.upgrade(hand_type_idx);
                        }
                    }


                    if selected_count <= 4 && state.money <= 4 {
                        let vagabond_count = state
                            .jokers
                            .iter()
                            .filter(|j| j.is_active() && j.id == JokerId::Vagabond)
                            .count();
                        for _ in 0..vagabond_count {
                            if !state.consumables.is_full() {
                                let all_tarots = TarotId::all();
                                let idx = state.rng.gen_range(0..all_tarots.len());
                                state.consumables.add(Consumable::Tarot(all_tarots[idx]));
                            }
                        }
                    }

                    if selected.iter().any(|c| c.rank == 8) {
                        let eight_ball_count = state
                            .jokers
                            .iter()
                            .filter(|j| j.is_active() && j.id == JokerId::EightBall)
                            .count();
                        for _ in 0..eight_ball_count {
                            if state.rng.gen_range(0..4) == 0 && !state.consumables.is_full() {
                                let all_tarots = TarotId::all();
                                let idx = state.rng.gen_range(0..all_tarots.len());
                                state.consumables.add(Consumable::Tarot(all_tarots[idx]));
                            }
                        }
                    }

                    if state.has_joker(JokerId::MidasMask) {
                        for (idx, card) in state.hand.iter_mut().enumerate() {
                            if ((play_mask >> idx) & 1) == 1 && card.is_face() {
                                card.enhancement = Enhancement::Gold;
                            }
                        }
                    }

                    if let Some(v_idx) = state
                        .jokers
                        .iter()
                        .position(|j| j.is_active() && j.id == JokerId::Vampire)
                    {
                        let mut enhancements_absorbed = 0;
                        for (idx, card) in state.hand.iter_mut().enumerate() {
                            if ((play_mask >> idx) & 1) == 1
                                && card.enhancement != Enhancement::None
                            {
                                enhancements_absorbed += 1;
                                card.enhancement = Enhancement::None;
                            }
                        }
                        if enhancements_absorbed > 0 {
                            state.jokers[v_idx]
                                .update_vampire_on_enhancement(enhancements_absorbed);
                        }
                    }

                    let hiker_count = state
                        .jokers
                        .iter()
                        .filter(|j| j.is_active() && j.id == JokerId::Hiker)
                        .count() as i64;
                    if hiker_count > 0 {
                        for (idx, card) in state.hand.iter_mut().enumerate() {
                            if ((play_mask >> idx) & 1) == 1 {
                                card.bonus_chips += 5 * hiker_count;
                            }
                        }
                    }

                    let todo_matches: Vec<usize> = state
                        .jokers
                        .iter()
                        .enumerate()
                        .filter(|(_, j)| {
                            j.enabled
                                && j.id == JokerId::ToDoList
                                && hand_type_idx == j.get_todo_hand_type() as usize
                        })
                        .map(|(i, _)| i)
                        .collect();
                    for idx in todo_matches {
                        let new_type = state.rng.gen_range(0..13) as u8;
                        state.jokers[idx].set_todo_hand_type(new_type);
                    }

                    if hand_type_idx == 8 || hand_type_idx == 9 {
                        let seance_count = state
                            .jokers
                            .iter()
                            .filter(|j| j.is_active() && j.id == JokerId::Seance)
                            .count();
                        for _ in 0..seance_count {
                            if !state.consumables.is_full() {
                                let all_spectrals = SpectralId::all();
                                let idx = state.rng.gen_range(0..all_spectrals.len());
                                state
                                    .consumables
                                    .add(Consumable::Spectral(all_spectrals[idx]));
                            }
                        }
                    }
                }

                let trigger_ctx = TriggerContext {
                    rng_value: state.rng.gen(),
                    has_face_card: selected.iter().any(|c| c.is_face()),
                    has_rank_2: selected.iter().any(|c| c.rank == 2),
                    has_rank_13: selected.iter().any(|c| c.rank == 13),
                    played_hand_type: hand_type_idx,
                    is_most_played_hand: is_most_played,
                    ..Default::default()
                };
                let play_trig = trigger_joker_slot_events(
                    GameEvent::HandPlayed,
                    &mut state.jokers,
                    &trigger_ctx,
                );
                for &idx in &play_trig.jokers_to_destroy {
                    if idx < state.jokers.len() && !state.jokers[idx].is_eternal {
                        state.jokers[idx].enabled = false;
                    }
                }

                for joker in &mut state.jokers {
                    if joker.is_active() && joker.id == JokerId::IceCream && joker.state.get_chips() <= 0 {
                        joker.enabled = false;
                    }
                }

                let glass_broken_count = score_result.glass_to_break.len() as i32;
                let mut face_cards_destroyed = 0;
                let mut surviving_play_mask = play_mask;
                if glass_broken_count > 0 {
                    let mut selected_idx = 0usize;
                    let mut hand_indices_to_break = Vec::new();
                    for (idx, card) in state.hand.iter().enumerate() {
                        if ((play_mask >> idx) & 1) == 1 {
                            if score_result.glass_to_break.contains(&selected_idx) {
                                if card.is_face() {
                                    face_cards_destroyed += 1;
                                }
                                hand_indices_to_break.push(idx);
                            }
                            selected_idx += 1;
                        }
                    }
                    let mut remaining_cards = Vec::with_capacity(state.hand.len());
                    let mut new_play_mask = 0u32;
                    for (idx, card) in state.hand.drain(..).enumerate() {
                        if hand_indices_to_break.contains(&idx) {
                            continue;
                        }
                        let new_idx = remaining_cards.len();
                        if ((play_mask >> idx) & 1) == 1 {
                            new_play_mask |= 1u32 << new_idx;
                        }
                        remaining_cards.push(card);
                    }
                    state.hand = remaining_cards;
                    surviving_play_mask = new_play_mask;

                    for joker in &mut state.jokers {
                        if joker.is_active() {
                            joker.update_glass_on_break(glass_broken_count);
                            if face_cards_destroyed > 0 {
                                joker.update_canio_on_face_destroyed(face_cards_destroyed);
                            }
                        }
                    }
                }

                purge_destroyed_jokers(state);

                let required = state.required_score();
                if state.score >= required {
                    let mut held_after = Vec::new();
                    for (idx, card) in state.hand.drain(..).enumerate() {
                        if ((surviving_play_mask >> idx) & 1) == 1 {
                            state.discarded.push(card);
                        } else {
                            held_after.push(card);
                        }
                    }
                    state.hand = held_after;
                    state.selected_mask = 0;

                    result.blind_cleared = true;
                    let boss_defeated = state.blind_type == Some(BlindType::Boss);
                    state.end_blind_boss_state(boss_defeated);
                    end_of_round_jokers(state);
                    state.end_of_round_stickers();
                    state.reward = state.calc_reward();
                    state.stage = Stage::PostBlind;
                } else if state.plays_left == 0 {
                    if state.score * 4 >= required {
                        if let Some(bones_idx) = state
                            .jokers
                            .iter()
                            .position(|j| j.is_active() && j.id == JokerId::MrBones)
                        {
                            state.jokers.remove(bones_idx);
                            state.selected_mask = 0;
                            result.blind_cleared = true;
                            let boss_defeated = state.blind_type == Some(BlindType::Boss);
                            state.end_blind_boss_state(boss_defeated);
                            end_of_round_jokers(state);
                    state.end_of_round_stickers();
                            state.reward = state.calc_reward();
                            state.stage = Stage::PostBlind;
                            return;
                        }
                    }
                    state.selected_mask = 0;
                    state.end_blind_boss_state(false);
                    state.stage = Stage::End(GameEnd::Lose);
                    result.done = true;
                } else {
                    // 補牌（The Serpent / 翻面 / Cerulean Bell / Crimson Heart 都在 draw_to_hand 裡處理）
                    state.consume_played_and_draw(surviving_play_mask);
                }
            }
        }

        ACTION_TYPE_DISCARD => {
            if state.discards_left > 0 && state.selected_mask > 0 {
                let mask = state.selected_mask;
                let selected_cards: Vec<Card> = state
                    .hand
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| ((mask >> i) & 1) == 1)
                    .map(|(_, c)| *c)
                    .collect();
                if selected_cards.is_empty() {
                    state.selected_mask = 0;
                    return;
                }

                result.cards_discarded = selected_cards.len() as i32;
                state.discard_with_seals(mask);
                state.discards_left -= 1;
                state.discards_used_this_blind += 1;
                state.selected_mask = 0;
                run_discard_effects(state, &selected_cards);
                state.draw_after_discard();

                result.hand_type_id = evaluate_active_hand_type_memo(state);
            }
        }

        ACTION_TYPE_SELL_JOKER => {
            execute_sell_joker(state, action_id as usize, result);
            result.hand_type_id = evaluate_active_hand_type_memo(state);
        }

        ACTION_TYPE_USE_CONSUMABLE => {
            {
                execute_use_consumable(state, action_id as usize, true);
                // HSM-17: 使用消耗品即「提交」本次選牌，解除選牌鎖定讓 agent 重新選牌。
                // 只在真的用掉消耗品時才清除（last_consumable_id 是每步開頭重置的閂鎖），
                // 否則不合法的 USE 會變成 mask 看不到的「取消選牌」後門（invariant I5 反例）
                if state.last_consumable_id >= 0 {
                    state.selected_mask = 0;
                }
                result.hand_type_id = evaluate_active_hand_type_memo(state);
            }
        }

        _ => {}
    }
}

/// 棄牌後的效果：紫色封印、棄牌類 Joker。一般棄牌與 The Hook 的強制棄牌共用。
/// 被 debuff 的牌沒有封印效果，也不算進看花色 / 點數的 Joker（遊戲的 is_suit / is_face / get_id 會略過 debuff 的牌）
fn run_discard_effects(state: &mut EnvState, cards: &[Card]) {
    if cards.is_empty() {
        return;
    }
    let live: Vec<Card> = cards.iter().copied().filter(|c| !c.debuffed).collect();
    let purple_count = live.iter().filter(|c| c.seal == Seal::Purple).count();
    for _ in 0..purple_count {
        if !state.consumables.is_full() {
            let all_tarots = TarotId::all();
            let idx = state.rng.gen_range(0..all_tarots.len());
            state.consumables.add(Consumable::Tarot(all_tarots[idx]));
        }
    }
        let face_count = live.iter().filter(|c| c.is_face()).count() as i32;
        let jack_count = live.iter().filter(|c| c.rank == 11).count() as i32;
        let king_count = live.iter().filter(|c| c.rank == 13).count() as i32;
        let mut suit_count = [0i32; 4];
        for card in &live {
            if (card.suit as usize) < 4 {
                suit_count[card.suit as usize] += 1;
            }
        }

        let discarded_hand_type = score_hand(cards).id.to_index();
        let trigger_ctx = TriggerContext {
            discarded_face_count: face_count,
            discarded_jack_count: jack_count,
            discarded_king_count: king_count,
            discarded_suit_count: suit_count,
            discarded_count: cards.len() as i32,
            discarded_hand_type,
            ..Default::default()
        };

        let trigger_result = trigger_joker_slot_events(
            GameEvent::CardDiscarded,
            &mut state.jokers,
            &trigger_ctx,
        );

        state.money += trigger_result.money_delta;

        for _ in 0..trigger_result.tarot_to_create {
            if !state.consumables.is_full() {
                let all_tarots = TarotId::all();
                let idx = state.rng.gen_range(0..all_tarots.len());
                state.consumables.add(Consumable::Tarot(all_tarots[idx]));
            }
        }

        for _ in 0..trigger_result.spectral_to_create {
            if !state.consumables.is_full() {
                let all_spectrals = SpectralId::all();
                let idx = state.rng.gen_range(0..all_spectrals.len());
                state.consumables.add(Consumable::Spectral(all_spectrals[idx]));
            }
        }

        for hand_idx in &trigger_result.hand_levels_to_upgrade {
            state.hand_levels.upgrade(*hand_idx);
        }

        for &idx in &trigger_result.jokers_to_destroy {
            if idx < state.jokers.len() && !state.jokers[idx].is_eternal {
                state.jokers[idx].enabled = false;
            }
        }
        purge_destroyed_jokers(state);
}

pub fn execute_use_consumable(state: &mut EnvState, index: usize, in_blind: bool) {
    use_consumable_inner(state, index, in_blind);
    // 遊戲：改花色、改強化（set_base / set_ability）時會重新判定 Boss debuff。
    // 只在真的用掉消耗品時（last_consumable_id 是每步開頭重置的閂鎖），否則不合法的 USE 會改變狀態（不變式 I5）
    if state.stage == Stage::Blind && state.last_consumable_id >= 0 {
        state.refresh_card_debuffs();
    }
}

fn use_consumable_inner(state: &mut EnvState, index: usize, in_blind: bool) {
    let Some(preview) = state.consumables.items.get(index) else {
        return;
    };
    let usable = if in_blind {
        consumable_usable_in_blind(preview, state)
    } else {
        consumable_usable_in_shop(preview, state)
    };
    if !usable {
        return;
    }

    let Some(consumable) = state.consumables.use_item(index) else {
        return;
    };
    state.last_consumable_id = consumable.to_global_index() as i32;

    match &consumable {
        Consumable::Planet(planet_id) => {
            let hand_type_idx = planet_id.hand_type_index();
            state.hand_levels.upgrade(hand_type_idx);
            state.planet_used_hand_types |= 1 << hand_type_idx;

            let trigger_ctx = TriggerContext::default();
            let _ = trigger_joker_slot_events(
                GameEvent::PlanetUsed,
                &mut state.jokers,
                &trigger_ctx,
            );
            state.planets_used_this_run += 1;
            state.last_used_consumable = Some(consumable);
        }
        Consumable::Tarot(tarot_id) => {
            state.tarots_used_this_run += 1;
            execute_tarot_effect(state, *tarot_id, &consumable);
        }
        Consumable::Spectral(spectral_id) => {
            execute_spectral_effect(state, *spectral_id, &consumable);
        }
    }

    purge_destroyed_jokers(state);
    state.sanitize_selection_mask();
}

fn execute_tarot_effect(state: &mut EnvState, tarot_id: TarotId, consumable: &Consumable) {
    let selected_indices: Vec<usize> = (0..state.hand.len())
        .filter(|&i| ((state.selected_mask >> i) & 1) == 1)
        .collect();

    match tarot_id {
        TarotId::TheMagician => state.enhance_cards(&selected_indices[..selected_indices.len().min(2)], Enhancement::Lucky),
        TarotId::TheEmpress => state.enhance_cards(&selected_indices[..selected_indices.len().min(2)], Enhancement::Mult),
        TarotId::TheHierophant => state.enhance_cards(&selected_indices[..selected_indices.len().min(2)], Enhancement::Bonus),
        TarotId::TheLovers => state.enhance_cards(&selected_indices[..selected_indices.len().min(1)], Enhancement::Wild),
        TarotId::TheChariot => state.enhance_cards(&selected_indices[..selected_indices.len().min(1)], Enhancement::Steel),
        TarotId::Justice => state.enhance_cards(&selected_indices[..selected_indices.len().min(1)], Enhancement::Glass),
        TarotId::TheDevil => state.enhance_cards(&selected_indices[..selected_indices.len().min(1)], Enhancement::Gold),
        TarotId::TheTower => state.enhance_cards(&selected_indices[..selected_indices.len().min(1)], Enhancement::Stone),
        TarotId::TheHermit => {
            let gain = state.money.max(0).min(20);
            state.money += gain;
        }
        TarotId::Strength => {
            for &idx in selected_indices.iter().take(2) {
                if idx < state.hand.len() {
                    state.hand[idx].rank = if state.hand[idx].rank >= 13 {
                        1
                    } else {
                        state.hand[idx].rank + 1
                    };
                }
            }
        }
        TarotId::TheHighPriestess => {
            let all_planets = PlanetId::all();
            for _ in 0..2 {
                if !state.consumables.is_full() {
                    let idx = state.rng.gen_range(0..all_planets.len());
                    state.consumables.add(Consumable::Planet(all_planets[idx]));
                }
            }
        }
        TarotId::TheEmperor => {
            let all_tarots = TarotId::all();
            for _ in 0..2 {
                if !state.consumables.is_full() {
                    let idx = state.rng.gen_range(0..all_tarots.len());
                    state.consumables.add(Consumable::Tarot(all_tarots[idx]));
                }
            }
        }
        TarotId::Temperance => {
            // 遊戲：所有持有 Joker 的售價總和（含被 debuff 的）
            let total_sell_value: i64 = state
                .jokers
                .iter()
                .filter(|j| j.enabled)
                .map(|j| j.sell_value)
                .sum();
            state.money += total_sell_value.min(50);
        }
        TarotId::TheStar => state.change_card_suits(&selected_indices[..selected_indices.len().min(3)], 1),
        TarotId::TheMoon => state.change_card_suits(&selected_indices[..selected_indices.len().min(3)], 3),
        TarotId::TheSun => state.change_card_suits(&selected_indices[..selected_indices.len().min(3)], 2),
        TarotId::TheWorld => state.change_card_suits(&selected_indices[..selected_indices.len().min(3)], 0),
        TarotId::TheHangedMan => {
            let to_destroy: Vec<usize> = selected_indices.iter().take(2).copied().collect();
            state.destroy_cards_from_hand(&to_destroy);
            state.selected_mask = 0;
        }
        TarotId::Death => {
            if selected_indices.len() >= 2 {
                let left = selected_indices[0];
                let right = selected_indices[1];
                // 遊戲：Death 複製牌的內容，不會搬動 Cerulean Bell 的強制選取
                let forced = state.hand[left].forced;
                state.hand[left] = state.hand[right];
                state.hand[left].forced = forced;
            }
        }
        TarotId::Judgement => {
            if state.jokers.len() < state.effective_joker_slot_limit() {
                // Judgement：依遊戲機率（70/25/5）生成一張隨機 Joker，不與已持有的重複（Showman 例外）
                let exclude = state.joker_exclusions(&[]);
                if let Some(joker_id) = JokerId::roll_offerable(&mut state.rng, &exclude) {
                    state.jokers.push(JokerSlot::new(joker_id));
                }
            }
        }
        TarotId::TheWheelOfFortune => {
            let eligible_indices: Vec<usize> = state
                .jokers
                .iter()
                .enumerate()
                .filter(|(_, j)| j.enabled && j.edition == Edition::Base)
                .map(|(i, _)| i)
                .collect();
            if !eligible_indices.is_empty() && state.rng.gen_range(0..4) == 0 {
                let idx = eligible_indices[state.rng.gen_range(0..eligible_indices.len())];
                let edition = match state.rng.gen_range(0..3) {
                    0 => Edition::Foil,
                    1 => Edition::Holographic,
                    _ => Edition::Polychrome,
                };
                state.jokers[idx].edition = edition;
            }
        }
        TarotId::TheFool => {
            if let Some(last) = state.last_used_consumable.clone() {
                if !state.consumables.is_full() {
                    state.consumables.add(last);
                }
            }
        }
    }

    if tarot_id != TarotId::TheFool {
        state.last_used_consumable = Some(consumable.clone());
    }
}

fn execute_spectral_effect(state: &mut EnvState, spectral_id: SpectralId, consumable: &Consumable) {
    let selected_indices: Vec<usize> = (0..state.hand.len())
        .filter(|&i| ((state.selected_mask >> i) & 1) == 1)
        .collect();

    match spectral_id {
        SpectralId::BlackHole => {
            state.hand_levels.upgrade_all();
        }
        SpectralId::Familiar => {
            if let Some(&idx) = selected_indices.first() {
                state.familiar_effect(idx, 3);
                state.selected_mask = 0;
            }
        }
        SpectralId::Grim => {
            if let Some(&idx) = selected_indices.first() {
                state.grim_effect(idx, 2);
                state.selected_mask = 0;
            }
        }
        SpectralId::Incantation => {
            if let Some(&idx) = selected_indices.first() {
                state.incantation_effect(idx, 4);
                state.selected_mask = 0;
            }
        }
        SpectralId::Talisman => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Gold);
            }
        }
        SpectralId::Aura => {
            if let Some(&idx) = selected_indices.first() {
                if idx < state.hand.len() {
                    let editions = Edition::all_common();
                    let edition = editions[state.rng.gen_range(0..editions.len())];
                    state.hand[idx].edition = edition;
                }
            }
        }
        SpectralId::Wraith => {
            if state.jokers.len() < state.effective_joker_slot_limit() {
                let joker_id = JokerId::random_rare(&mut state.rng);
                state.jokers.push(JokerSlot::new(joker_id));
            }
            state.money = 0;
        }
        SpectralId::Sigil => {
            let suit = state.rng.gen_range(0..4);
            state.convert_all_hand_to_suit(suit);
        }
        SpectralId::Ouija => {
            let rank = state.rng.gen_range(1..=13);
            state.convert_all_hand_to_rank(rank);
            state.hand_size_modifier -= 1;
        }
        SpectralId::Ectoplasm => {
            let non_negative_jokers: Vec<usize> = state
                .jokers
                .iter()
                .enumerate()
                .filter(|(_, j)| j.enabled && !j.is_negative)
                .map(|(i, _)| i)
                .collect();
            if !non_negative_jokers.is_empty() {
                let idx = non_negative_jokers[state.rng.gen_range(0..non_negative_jokers.len())];
                state.jokers[idx].is_negative = true;
                state.hand_size_modifier -= 1;
            }
        }
        SpectralId::Immolate => {
            let indices: Vec<usize> = if !selected_indices.is_empty() {
                selected_indices.iter().take(5).copied().collect()
            } else {
                let mut pool: Vec<usize> = (0..state.hand.len()).collect();
                let mut picked = Vec::new();
                while picked.len() < 5 && !pool.is_empty() {
                    let r = state.rng.gen_range(0..pool.len());
                    picked.push(pool.remove(r));
                }
                picked
            };
            state.immolate_effect(&indices);
            state.selected_mask = 0;
        }
        SpectralId::Ankh => {
            let enabled_jokers: Vec<usize> = state
                .jokers
                .iter()
                .enumerate()
                .filter(|(_, j)| j.enabled)
                .map(|(i, _)| i)
                .collect();
            if !enabled_jokers.is_empty() {
                let keep_idx = enabled_jokers[state.rng.gen_range(0..enabled_jokers.len())];
                let mut copied = state.jokers[keep_idx].clone();
                if copied.is_negative {
                    copied.is_negative = false;
                }
                let mut survivors = Vec::new();
                for (i, j) in state.jokers.drain(..).enumerate() {
                    if i == keep_idx || j.is_eternal {
                        survivors.push(j);
                    }
                }
                state.jokers = survivors;
                if state.jokers.len() < state.effective_joker_slot_limit() {
                    state.jokers.push(copied);
                }
            }
        }
        SpectralId::DejaVu => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Red);
            }
        }
        SpectralId::Hex => {
            let enabled_jokers: Vec<usize> = state
                .jokers
                .iter()
                .enumerate()
                .filter(|(_, j)| j.enabled)
                .map(|(i, _)| i)
                .collect();
            if !enabled_jokers.is_empty() {
                let keep_idx = enabled_jokers[state.rng.gen_range(0..enabled_jokers.len())];
                state.jokers[keep_idx].edition = Edition::Polychrome;
                let mut survivors = Vec::new();
                for (i, j) in state.jokers.drain(..).enumerate() {
                    if i == keep_idx || j.is_eternal {
                        survivors.push(j);
                    }
                }
                state.jokers = survivors;
            }
        }
        SpectralId::Trance => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Blue);
            }
        }
        SpectralId::Medium => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Purple);
            }
        }
        SpectralId::Cryptid => {
            if let Some(&idx) = selected_indices.first() {
                state.copy_cards_to_deck(&[idx, idx]);
            }
        }
        SpectralId::TheSoul => {
            if state.jokers.len() < state.effective_joker_slot_limit() {
                let joker_id = JokerId::random_legendary(&mut state.rng);
                state.jokers.push(JokerSlot::new(joker_id));
            }
        }
    }
    state.last_used_consumable = Some(consumable.clone());
}

fn execute_post_blind_logic(
    state: &mut EnvState,
    action_type: i32,
    _result: &mut StepResult,
) {
    if action_type == ACTION_TYPE_CASH_OUT {
        state.money += state.reward;
        state.reward = 0;

        let face_cards_in_hand = state
            .hand
            .iter()
            .filter(|c| !c.debuffed && c.is_face())
            .count();
        let reserved_parking_count = state
            .jokers
            .iter()
            .filter(|j| j.is_active() && j.id == JokerId::ReservedParking)
            .count();
        let mime_mult = if state.has_joker(JokerId::Mime) { 2 } else { 1 };
        for _ in 0..(face_cards_in_hand * reserved_parking_count * mime_mult) {
            if state.rng.gen_bool(0.5) {
                state.money += 1;
            }
        }

        if state.blind_type == Some(BlindType::Boss) {
            let mut inv_bonus = 0i64;
            for tag in &mut state.tags {
                if !tag.used && tag.id == TagId::InvestmentTag {
                    tag.used = true;
                    inv_bonus += 25;
                }
            }
            state.money += inv_bonus;
        }

        let blue_seal_count = state.hand.iter().filter(|c| c.seal == Seal::Blue && !c.debuffed).count();
        if blue_seal_count > 0 {
            if let Some(&last_hand_type) = state.played_hand_types.last() {
                if let Some(planet_id) = PlanetId::from_hand_type_index(last_hand_type) {
                    for _ in 0..blue_seal_count {
                        if !state.consumables.is_full() {
                            state.consumables.add(Consumable::Planet(planet_id));
                        }
                    }
                }
            }
        }


        state.deck.append(&mut state.hand);
        state.deck.append(&mut state.discarded);
        for card in &mut state.deck {
            card.face_down = false;
        }
        state.selected_mask = 0;

        state.stage = Stage::Shop;
        state.refresh_shop();
        execute_tag_effects(state);
    }
}


/// 回合結束（打過 Blind）時 Joker 自己的能力：Gift Card、Egg、Turtle Bean、Invisible Joker、Popcorn…。
/// 遊戲在同一個回合結束迴圈裡，每張 Joker 先做自己的能力，再算 Rental / Perishable，所以要在 end_of_round_stickers 之前
pub fn end_of_round_jokers(state: &mut EnvState) {
    let gift_card_count = state
        .jokers
        .iter()
        .filter(|j| j.is_active() && j.id == JokerId::GiftCard)
        .count() as i64;
    for joker in state.jokers.iter_mut() {
        if !joker.enabled {
            continue;
        }
        // Gift Card 給所有持有的 Joker 加售價（含被 debuff 的）
        if gift_card_count > 0 {
            joker.sell_value += gift_card_count;
        }
        // 以下是 Joker 自己的能力，被 debuff 時不觸發
        if joker.debuffed {
            continue;
        }
        if joker.id == JokerId::Egg {
            joker.sell_value += 3;
        }
        if joker.id == JokerId::SteakJoker {
            joker.sell_value -= 1;
            if joker.sell_value <= 0 {
                joker.enabled = false;
            }
        }
        if joker.id == JokerId::TurtleBean && joker.update_turtle_bean_on_round() {
            joker.enabled = false;
        }
        if joker.id == JokerId::InvisibleJoker {
            joker.counter += 1;
        }
    }

    let trigger_ctx = TriggerContext {
        rng_value: state.rng.gen(),
        ..Default::default()
    };
    let trigger_result =
        trigger_joker_slot_events(GameEvent::RoundEnded, &mut state.jokers, &trigger_ctx);

    for &idx in &trigger_result.jokers_to_destroy {
        if idx < state.jokers.len() && !state.jokers[idx].is_eternal {
            state.jokers[idx].enabled = false;
        }
    }
    for joker in &mut state.jokers {
        if joker.is_active() && joker.id == JokerId::Popcorn && joker.state.get_mult() <= 0 {
            joker.enabled = false;
        }
    }
    purge_destroyed_jokers(state);
}

fn execute_tag_effects(state: &mut EnvState) {
    let topup_count = state.tags.iter().filter(|t| !t.used && t.id == TagId::TopUpTag).count();
    if topup_count > 0 {
        let common_jokers: Vec<JokerId> = JokerId::all_shop_eligible()
            .into_iter()
            .filter(|j| j.rarity() == 1)
            .collect();
        let effective_slots = state.effective_joker_slot_limit();
        for _ in 0..topup_count {
            for _ in 0..2 {
                if state.jokers.len() < effective_slots && !common_jokers.is_empty() {
                    let idx = state.rng.gen_range(0..common_jokers.len());
                    state.jokers.push(JokerSlot::new(common_jokers[idx]));
                }
            }
        }
        for tag in &mut state.tags {
            if !tag.used && tag.id == TagId::TopUpTag {
                tag.used = true;
            }
        }
    }

    let charm_count = state.tags.iter().filter(|t| !t.used && t.id == TagId::CharmTag).count();
    for _ in 0..charm_count {
        let all_tarots = TarotId::all();
        for _ in 0..2 {
            if !state.consumables.is_full() {
                let idx = state.rng.gen_range(0..all_tarots.len());
                state.consumables.add(Consumable::Tarot(all_tarots[idx]));
            }
        }
    }
    for tag in &mut state.tags {
        if !tag.used && tag.id == TagId::CharmTag {
            tag.used = true;
        }
    }

    let meteor_count = state
        .tags
        .iter()
        .filter(|t| !t.used && (t.id == TagId::MeteorTag || t.id == TagId::CelestialTag))
        .count();
    for _ in 0..meteor_count {
        let all_planets = PlanetId::all();
        for _ in 0..2 {
            if !state.consumables.is_full() {
                let idx = state.rng.gen_range(0..all_planets.len());
                state.consumables.add(Consumable::Planet(all_planets[idx]));
            }
        }
    }
    for tag in &mut state.tags {
        if !tag.used && (tag.id == TagId::MeteorTag || tag.id == TagId::CelestialTag) {
            tag.used = true;
        }
    }

    let ethereal_count = state.tags.iter().filter(|t| !t.used && t.id == TagId::EtherealTag).count();
    for _ in 0..ethereal_count {
        if !state.consumables.is_full() {
            let all_spectrals = SpectralId::all();
            let idx = state.rng.gen_range(0..all_spectrals.len());
            state.consumables.add(Consumable::Spectral(all_spectrals[idx]));
        }
    }
    for tag in &mut state.tags {
        if !tag.used && tag.id == TagId::EtherealTag {
            tag.used = true;
        }
    }

    let eligible = JokerId::all_shop_eligible();
    let max_jokers = state.effective_joker_slot_limit();
    let mut pending_jokers: Vec<JokerSlot> = Vec::new();
    for ti in 0..state.tags.len() {
        if state.tags[ti].used {
            continue;
        }
        let tid = state.tags[ti].id;
        match tid {
            TagId::BuffoonTag => {
                if state.jokers.len() + pending_jokers.len() < max_jokers {
                    let pending: Vec<JokerId> = pending_jokers.iter().map(|j| j.id).collect();
                    let exclude = state.joker_exclusions(&pending);
                    if let Some(id) = JokerId::roll_offerable(&mut state.rng, &exclude) {
                        pending_jokers.push(JokerSlot::new(id));
                    }
                }
                state.tags[ti].used = true;
            }
            TagId::UncommonTag => {
                let pool: Vec<JokerId> = eligible.iter().copied().filter(|j| j.rarity() == 2).collect();
                if state.jokers.len() + pending_jokers.len() < max_jokers && !pool.is_empty() {
                    let idx = state.rng.gen_range(0..pool.len());
                    pending_jokers.push(JokerSlot::new(pool[idx]));
                }
                state.tags[ti].used = true;
            }
            TagId::RareTag => {
                let pool: Vec<JokerId> = eligible.iter().copied().filter(|j| j.rarity() == 3).collect();
                if state.jokers.len() + pending_jokers.len() < max_jokers && !pool.is_empty() {
                    let idx = state.rng.gen_range(0..pool.len());
                    pending_jokers.push(JokerSlot::new(pool[idx]));
                }
                state.tags[ti].used = true;
            }
            TagId::NegativeTag => {
                if let Some(first_shop) = state.shop.items.first_mut() {
                    first_shop.joker.is_negative = true;
                    first_shop.cost = 0;
                    state.tags[ti].used = true;
                }
            }
            TagId::FoilTag => {
                if let Some(first_shop) = state.shop.items.first_mut() {
                    first_shop.joker.edition = Edition::Foil;
                    first_shop.cost = 0;
                    state.tags[ti].used = true;
                }
            }
            TagId::HolographicTag => {
                if let Some(first_shop) = state.shop.items.first_mut() {
                    first_shop.joker.edition = Edition::Holographic;
                    first_shop.cost = 0;
                    state.tags[ti].used = true;
                }
            }
            TagId::PolychromeTag => {
                if let Some(first_shop) = state.shop.items.first_mut() {
                    first_shop.joker.edition = Edition::Polychrome;
                    first_shop.cost = 0;
                    state.tags[ti].used = true;
                }
            }
            TagId::CouponTag => {
                for item in &mut state.shop.items {
                    item.cost = 0;
                }
                for pack in &mut state.shop_packs {
                    pack.cost = 0;
                }
                state.tags[ti].used = true;
            }
            TagId::D6Tag => {
                state.shop.reroll_cost = 0;
                state.tags[ti].used = true;
            }
            TagId::OrbitalTag => {
                let ht = state.rng.gen_range(0..13);
                state.hand_levels.upgrade(ht);
                state.hand_levels.upgrade(ht);
                state.hand_levels.upgrade(ht);
                state.tags[ti].used = true;
            }
            _ => {}
        }
    }
    state.jokers.extend(pending_jokers);

    let standard_count = state.tags.iter().filter(|t| !t.used && t.id == TagId::StandardTag).count();
    if standard_count > 0 {
        let mut cards = Vec::new();
        for _ in 0..(standard_count * 3) {
            let rank = state.rng.gen_range(1..=13) as u8;
            let suit = state.rng.gen_range(0..4) as u8;
            cards.push(Card::new(rank, suit));
        }
        state.add_cards_to_deck(cards);
        for tag in &mut state.tags {
            if !tag.used && tag.id == TagId::StandardTag {
                tag.used = true;
            }
        }
    }
}

/// 賣 Joker（商店與 Blind 中都可以賣，遊戲允許）。
/// 被 debuff 的 Joker 賣掉時沒有自己的「賣出」能力（Luchador、Diet Cola、Invisible Joker）。
/// Blind 中：Luchador 停用 Boss；Verdant Leaf 在賣出任何 Joker 後停用。停用後分數已達標就直接過關（遊戲的 Blind:disable）
pub fn execute_sell_joker(state: &mut EnvState, index: usize, result: &mut StepResult) {
    if index >= state.jokers.len() || !state.jokers[index].enabled || state.jokers[index].is_eternal {
        return;
    }
    let sold_joker = state.jokers.remove(index);
    let sell_value = sold_joker.sell_value;
    let had_ability = sold_joker.is_active();
    state.last_sold_joker_id = sold_joker.id.to_index() as i32;

    if had_ability && sold_joker.id == JokerId::DietCola {
        state.tags.push(Tag::new(TagId::DoubleTag));
    }

    if had_ability && sold_joker.id == JokerId::InvisibleJoker && sold_joker.counter >= 2 {
        // 遊戲：從持有的 Joker 中隨機複製一張（含被 debuff 的）
        let owned: Vec<usize> =
            state.jokers.iter().enumerate().filter(|(_, j)| j.enabled).map(|(i, _)| i).collect();
        if !owned.is_empty() && state.jokers.len() < state.effective_joker_slot_limit() {
            let target_idx = owned[state.rng.gen_range(0..owned.len())];
            let mut copied = state.jokers[target_idx].clone();
            if copied.is_negative {
                copied.is_negative = false;
            }
            if copied.id == JokerId::InvisibleJoker {
                copied.counter = 0;
            }
            state.jokers.push(copied);
        }
    }

    state.money += sell_value;

    let trigger_ctx = TriggerContext::default();
    let _ = trigger_joker_slot_events(GameEvent::JokerSold, &mut state.jokers, &trigger_ctx);

    if state.stage == Stage::Blind {
        // 持有的 Joker 變了（例如賣掉 Smeared Joker），牌的 debuff 要重算
        state.refresh_card_debuffs();
        let disable = (had_ability && sold_joker.id == JokerId::Luchador)
            || state.active_boss() == Some(BossBlind::Verdant);
        if disable && state.active_boss().is_some() {
            state.disable_boss();
            if state.score >= state.required_score() {
                state.selected_mask = 0;
                result.blind_cleared = true;
                state.end_blind_boss_state(true);
                end_of_round_jokers(state);
                    state.end_of_round_stickers();
                state.reward = state.calc_reward();
                state.stage = Stage::PostBlind;
            }
        }
    }
}

fn execute_shop_logic(
    state: &mut EnvState,
    action_type: i32,
    action_id: u32,
    result: &mut StepResult,
) {
    match action_type {
        ACTION_TYPE_BUY_JOKER => {
            let index = action_id as usize;
            if let Some(item) = state.shop.items.get(index) {
                let extra_neg_slot = usize::from(item.joker.is_negative);
                if state.can_afford(item.cost)
                    && state.jokers.len()
                        < (state.effective_joker_slot_limit() + extra_neg_slot).min(crate::game::JOKER_SLOTS)
                {
                    let cost = item.cost;
                    result.action_cost = cost;
                    state.money -= cost;
                    if let Some(bought) = state.shop.buy(index) {
                        let mut joker = bought.joker;
                        if joker.id == JokerId::ToDoList {
                            let hand_type = state.rng.gen_range(0..13) as u8;
                            joker.set_todo_hand_type(hand_type);
                        }
                        state.jokers.push(joker);
                    }
                }
            }
        }

        ACTION_TYPE_NEXT_ROUND => {
            state.shop.reroll_cost = 5;

            let perkeo_count = state
                .jokers
                .iter()
                .filter(|j| j.is_active() && j.id == JokerId::Perkeo)
                .count();
            for _ in 0..perkeo_count {
                let items_len = state.consumables.items.len();
                if items_len > 0 {
                    let idx = state.rng.gen_range(0..items_len);
                    let copy = state.consumables.items[idx].clone();
                    // HSM-10: 原本直接 push 繞過容量，消耗品會無限增長且超出觀測
                    state.consumables.add(copy);
                }
            }

            let current_blind = state.blind_type.unwrap_or(BlindType::Small);
            if current_blind == BlindType::Boss {
                for joker in &mut state.jokers {
                    if joker.is_active() && joker.id == JokerId::Campfire {
                        joker.state = JokerState::accumulator(0, 0, 1.0);
                    }
                }

                if state.advance_ante() {
                    state.blind_type = None;
                    state.boss_blind = None;
                    // HSM-9: 新 Ante 開始即揭示 Boss（advance_ante 之後，Ante 8 會抽 showdown boss）
                    state.roll_upcoming_boss();
                    state.stage = Stage::PreBlind;
                    state.round += 1;

                    if state.deck_type == DeckType::Anaglyph {
                        state.tags.push(Tag::new(TagId::DoubleTag));
                    }

                    state.update_jokers(JokerId::Rocket, |j| {
                        j.increment_rocket_money();
                    });
                } else {
                    state.stage = Stage::End(GameEnd::Win);
                    result.done = true;
                }
            } else {
                state.stage = Stage::PreBlind;
                state.round += 1;
            }

            // （Perishable / Rental 在回合結束時處理：EnvState::end_of_round_stickers，遊戲的 end_round）
        }

        ACTION_TYPE_REROLL => {
            let chaos_free_reroll = state
                .jokers
                .iter()
                .any(|j| j.is_active() && j.has_chaos_free_reroll());
            let reroll_cost = state.current_reroll_cost();

            if state.can_afford(reroll_cost) {
                result.action_cost = reroll_cost;
                state.money -= reroll_cost;
                state.reroll_shop();

                if chaos_free_reroll {
                    state.update_first_joker(JokerId::ChaosTheClown, |j| {
                        j.use_chaos_free_reroll();
                    });
                }

                state.rerolls_this_run += 1;
                state.update_jokers(JokerId::Flash, |j| {
                    j.state.add_mult(2);
                });
            }
        }

        ACTION_TYPE_SELL_JOKER => {
            execute_sell_joker(state, action_id as usize, result);
        }

        ACTION_TYPE_USE_CONSUMABLE => {
            execute_use_consumable(state, action_id as usize, false);
        }

        ACTION_TYPE_BUY_VOUCHER => {
            if let Some(voucher_id) = state.shop_voucher {
                let cost = state.voucher_effects.apply_discount(voucher_id.cost()).max(1);
                if state.can_afford(cost) && state.voucher_effects.buy(voucher_id) {
                    result.action_cost = cost;
                    state.money -= cost;
                    state.shop_voucher = None;
                    state.sync_consumable_capacity();

                    if matches!(voucher_id, VoucherId::ClearanceSale | VoucherId::Liquidation) {
                        for item in &mut state.shop.items {
                            item.cost = (item.cost as f32 * 0.75).ceil().max(1.0) as i64;
                        }
                        for pack in &mut state.shop_packs {
                            pack.cost = (pack.cost as f32 * 0.75).ceil().max(1.0) as i64;
                        }
                    }
                    if matches!(voucher_id, VoucherId::PaintBrush | VoucherId::Palette) {
                        for j in &mut state.jokers {
                            j.sell_value += 3;
                        }
                    }
                }
            }
        }

        ACTION_TYPE_BUY_PACK => {
            let index = action_id as usize;
            if let Some(pack) = state.shop_packs.get(index).cloned() {
                if state.can_afford(pack.cost) {
                    let cost = pack.cost;
                    result.action_cost = cost;
                    state.money -= cost;

                    if state.has_joker(JokerId::Hallucination) && state.rng.gen_range(0..2) == 0 {
                        let tarot_id = TarotId::from_index(state.rng.gen_range(0..22));
                        if let Some(tarot) = tarot_id {
                            state.consumables.add(Consumable::Tarot(tarot));
                        }
                    }

                    let full_pack_type = pack.pack_type.to_pack_type();
                    let owned: Vec<JokerId> = state.jokers.iter().map(|j| j.id).collect();
                    let showman = state.has_showman();
                    let contents = PackContents::generate_excluding(full_pack_type, &mut state.rng, &owned, showman);
                    let pick_count = full_pack_type.pick_count();
                    let effective_joker_slots = state.effective_joker_slot_limit();

                    for item in contents.items.into_iter().take(pick_count) {
                        match item {
                            PackItem::Tarot(tarot_id) => {
                                state.consumables.add(Consumable::Tarot(tarot_id));
                            }
                            PackItem::Planet(planet_id) => {
                                state.consumables.add(Consumable::Planet(planet_id));
                            }
                            PackItem::Spectral(spectral_id) => {
                                state.consumables.add(Consumable::Spectral(spectral_id));
                            }
                            PackItem::Joker(joker_id, edition) => {
                                if state.jokers.len() < effective_joker_slots {
                                    let mut new_joker = JokerSlot::new(joker_id);
                                    new_joker.edition = edition;
                                    state.roll_pack_joker_stickers(&mut new_joker);
                                    state.jokers.push(new_joker);
                                }
                            }
                            PackItem::PlayingCard(card) => {
                                state.add_cards_to_deck(vec![card]);
                            }
                        }
                    }

                    state.shop_packs.remove(index);
                }
            }
        }

        _ => {}
    }
}

// ============================================================================
// 狀態機回歸測試（HSM-9 ~ HSM-12）
// ============================================================================
#[cfg(test)]
mod state_machine_tests {
    use super::*;
    use crate::game::{BlindType, Stage, ACTION_TYPE_SELECT, HAND_SIZE, JOKER_SLOTS};
    use crate::service::state::EnvState;

    fn into_blind(state: &mut EnvState) {
        state.stage = Stage::PreBlind;
        execute_step_logic(state, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(state.stage, Stage::Blind);
    }

    #[test]
    fn hsm9_boss_is_visible_from_ante_start_and_activated_on_boss_blind() {
        let mut state = EnvState::new(7);
        let upcoming = state.upcoming_boss;
        assert!(upcoming.is_some(), "boss must be rolled at game start");
        assert_eq!(state.visible_boss(), upcoming);
        // Small blind: boss effects must NOT be active
        into_blind(&mut state);
        assert_eq!(state.blind_type, Some(BlindType::Small));
        assert_eq!(state.boss_blind, None);
        // Jump to the boss: activates exactly the revealed boss
        state.stage = Stage::PreBlind;
        state.blind_type = Some(BlindType::Big);
        execute_step_logic(&mut state, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(state.blind_type, Some(BlindType::Boss));
        assert_eq!(state.boss_blind, upcoming);
    }

    #[test]
    fn hsm9_skipping_big_does_not_activate_boss_effects_in_preblind() {
        let mut state = EnvState::new(11);
        execute_step_logic(&mut state, ACTION_TYPE_SKIP_BLIND, 0, &[]);
        execute_step_logic(&mut state, ACTION_TYPE_SKIP_BLIND, 0, &[]);
        assert_eq!(state.stage, Stage::PreBlind);
        assert_eq!(state.boss_blind, None);
        assert!(state.visible_boss().is_some());
    }

    #[test]
    fn hsm9_new_ante_rolls_new_boss() {
        let mut state = EnvState::new(3);
        state.stage = Stage::Shop;
        state.blind_type = Some(BlindType::Boss);
        state.upcoming_boss = None;
        execute_step_logic(&mut state, ACTION_TYPE_NEXT_ROUND, 0, &[]);
        assert_eq!(state.ante.to_int(), 2);
        assert_eq!(state.stage, Stage::PreBlind);
        assert!(state.upcoming_boss.is_some());
    }

    #[test]
    fn hsm10_hand_never_exceeds_observable_slots() {
        let mut state = EnvState::new(5);
        state.hand_size_modifier = 5; // e.g. several Ouija / Juggler effects
        assert_eq!(state.effective_hand_size(), HAND_SIZE);
        into_blind(&mut state);
        assert!(state.hand.len() <= HAND_SIZE);
    }

    #[test]
    fn hsm10_jokers_capped_at_observable_slots() {
        let mut state = EnvState::new(5);
        for _ in 0..JOKER_SLOTS {
            let mut j = JokerSlot::new(JokerId::Joker);
            j.is_negative = true;
            state.jokers.push(j);
        }
        assert_eq!(state.effective_joker_slot_limit(), JOKER_SLOTS);
        state.jokers.push(JokerSlot::new(JokerId::Joker));
        state.stage = Stage::Shop;
        execute_step_logic(&mut state, ACTION_TYPE_REROLL, 0, &[]);
        assert!(state.jokers.len() <= JOKER_SLOTS);
    }

    #[test]
    fn hsm10_perkeo_respects_consumable_capacity() {
        let mut state = EnvState::new(5);
        state.stage = Stage::Shop;
        state.blind_type = Some(BlindType::Small);
        state.jokers.push(JokerSlot::new(JokerId::Perkeo));
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        execute_step_logic(&mut state, ACTION_TYPE_NEXT_ROUND, 0, &[]);
        assert!(state.consumables.items.len() <= state.consumables.capacity);
    }

    #[test]
    fn hsm11_empty_hand_in_blind_ends_game_instead_of_deadlock() {
        let mut state = EnvState::new(9);
        into_blind(&mut state);
        state.deck.clear();
        state.discarded.append(&mut state.hand);
        state.consumables.items.clear();
        let r = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 1, &[]);
        assert!(r.done);
        assert!(matches!(state.stage, Stage::End(GameEnd::Lose)));
    }

    #[test]
    fn hsm12_select_more_than_five_keeps_lowest_five() {
        let mut state = EnvState::new(13);
        into_blind(&mut state);
        assert_eq!(state.hand.len(), HAND_SIZE);
        execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0b1111_1111, &[]);
        assert_eq!(state.selected_mask, 0b0001_1111);
    }

    #[test]
    fn hsm17_selection_must_be_committed_before_reselecting() {
        let mut state = EnvState::new(17);
        into_blind(&mut state);
        execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0b0000_0011, &[]);
        let mask = crate::service::action_mask_from_state(&state, false).data;
        assert_eq!(mask[0], 0.0, "SELECT locked while a selection is pending");
        assert_eq!(mask[1], 1.0, "PLAY available");
        // engine also refuses the re-select
        execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0b0000_0110, &[]);
        assert_eq!(state.selected_mask, 0b0000_0011);
        // committing (discard) unlocks selection
        execute_step_logic(&mut state, ACTION_TYPE_DISCARD, 0, &[]);
        assert_eq!(state.selected_mask, 0);
        let mask = crate::service::action_mask_from_state(&state, false).data;
        assert_eq!(mask[0], 1.0);
    }

    #[test]
    fn hsm17_no_infinite_select_loop_under_any_policy() {
        // 只選「第一個合法 action_type」的策略也必定在有限步內推進遊戲
        let mut state = EnvState::new(23);
        for _ in 0..3000 {
            if matches!(state.stage, Stage::End(_)) {
                break;
            }
            let mask = crate::service::action_mask_from_state(&state, false).data;
            let t = (0..crate::game::ACTION_TYPE_COUNT as usize).find(|&i| mask[i] > 0.5).unwrap() as i32;
            let aid = if t == ACTION_TYPE_SELECT { 0b1 } else { 0 };
            execute_step_logic(&mut state, t, aid, &[]);
        }
        assert!(matches!(state.stage, Stage::End(_)));
        assert!(state.episode_step < crate::game::MAX_STEPS, "game should end by play, not by step cap");
    }
}
