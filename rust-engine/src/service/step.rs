//! 遊戲核心狀態機（Step 執行引擎）
//!
//! 從 `main.rs` 抽離為獨立公開模組，負責單步狀態轉換、Boss 規則約束、
//! 牌庫守恆抽牌、小丑事件觸發與自毀清理，並支援單元測試與異變測試直接驗證。

use rand::seq::SliceRandom;
use rand::Rng;

use super::action_mask::consumable_usable;
use super::scoring::{build_held_hand, build_selected_hand};
use super::state::{BoosterPack, BoosterPackType, ConsumableKind, EnvState, OpenPack, PackCard, PackSize};
use crate::game::{
    joker_def::JokerState, score_hand, score_hand_with_rules, trigger_joker_slot_events, BlindType,
    BossBlind, Card, Consumable, DeckType, Edition, Enhancement, GameEnd, GameEvent, JokerId,
    JokerRules, JokerSlot, PlanetId, Seal, SpectralId, Stage, Tag, TagId,
    TarotId, TriggerContext, VoucherId, ACTION_TYPE_BUY_JOKER, ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_CASH_OUT, ACTION_TYPE_DISCARD, ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PLAY, ACTION_TYPE_REROLL, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_JOKER, ACTION_TYPE_SKIP_BLIND, ACTION_TYPE_USE_CONSUMABLE, HAND_SIZE,
    ACTION_TYPE_PICK_PACK_CARD, ACTION_TYPE_SKIP_PACK, ACTION_TYPE_REROLL_BOSS, ACTION_TYPE_SELL_CONSUMABLE,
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
    /// True only when the external episode step budget ended an otherwise live game.
    pub truncated: bool,
    /// Post-action state before the external time limit replaces its stage/pack.
    /// Allocated only on a true time limit, for value bootstrapping by callers.
    pub truncation_state: Option<Box<EnvState>>,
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
            truncated: false,
            truncation_state: None,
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

    if state.open_pack.is_some() {
        // 0.3：打開卡包時只處理卡包的動作（遊戲的卡包狀態）
        let before = shop_price_fingerprint(state);
        execute_pack_logic(state, action_type, action_id, &mut result);
        // 商店裡開的卡包：拿到 / 毀掉 Astronomer 之類會改變商店價格
        reprice_if_changed(state, &before);
    } else {
        execute_stage_logic(state, action_type, action_id, &mut result);
    }

    // 步尾整理（卡包與一般階段共用）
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
    let step_cap = if state.endless_mode { MAX_STEPS * 4 } else { MAX_STEPS };
    if !result.done && state.episode_step >= step_cap {
        result.truncation_state = Some(Box::new(state.clone()));
        state.open_pack = None;
        state.stage = Stage::End(GameEnd::Lose);
        result.done = true;
        result.truncated = true;
    }

    result.score_delta = (state.score - score_before) as i64;
    result.money_delta = state.money - money_before;

    result
}

/// 一般階段（沒有打開的卡包）的動作
/// 0.7 PLAY_BEST 要打出的牌：Boss 規則感知（The Psychic 補滿 5 張、The Eye/The Mouth 避開禁用牌型）
/// ＋牌型等級／Joker 計分感知的最佳合法出牌（0 = 沒有可打的牌）。Cerulean Bell 強制的牌一定在裡面
pub fn play_best_mask(state: &EnvState) -> u32 {
    super::play_best::smart_play_best_mask(state)
}

/// 0.8 DISCARD_BEST 要棄掉的牌：保留鋼鐵/金/藍封/關鍵 Joker 牌與最強牌型核心，優先棄紫封與低雜牌（最多 5 張）
pub fn discard_best_mask(state: &EnvState) -> u32 {
    super::play_best::smart_discard_best_mask(state)
}

fn execute_stage_logic(state: &mut EnvState, action_type: i32, action_id: u32, result: &mut StepResult) {
    if action_type == crate::game::ACTION_TYPE_PLAY_BEST {
        // 巨集：先在所有 Joker 正面朝上時排好 Joker（含 Brainstorm / Blueprint），挑最佳合法高分牌，
        // 再合法調整出牌／留手順序（Photograph+Chad、+Mult 左於 Glass/Steel），最後照一般 PLAY 處理
        if state.stage == Stage::Blind && state.open_pack.is_none() && state.plays_left > 0 {
            super::play_best::optimize_joker_order(state);
            let m = play_best_mask(state);
            if m != 0 {
                let m = super::play_best::optimize_hand_order_for_mask(state, m);
                if m.count_ones() == 1 {
                    super::play_best::optimize_joker_order_for_phase(
                        state,
                        super::play_best::JokerPhase::PlayDna,
                    );
                }
                state.selected_mask = m;
                execute_stage_logic(state, ACTION_TYPE_PLAY, 0, result);
            }
        }
        return;
    }
    if action_type == crate::game::ACTION_TYPE_DISCARD_BEST {
        if state.stage == Stage::Blind && state.open_pack.is_none() && state.discards_left > 0 {
            super::play_best::optimize_joker_order_for_phase(
                state,
                super::play_best::JokerPhase::FirstDiscard,
            );
            let m = discard_best_mask(state);
            if m != 0 {
                state.selected_mask = m;
                execute_stage_logic(state, ACTION_TYPE_DISCARD, 0, result);
            }
        }
        return;
    }
    match state.stage {
        Stage::PreBlind => match action_type {
            ACTION_TYPE_SELECT_BLIND => {
                execute_select_blind_logic(state);
            }
            // 遊戲：選 Blind 時也能賣 Joker / 消耗品、用不需要手牌的消耗品、重抽 Boss
            ACTION_TYPE_SELL_JOKER => {
                execute_sell_joker(state, action_id as usize, result);
            }
            ACTION_TYPE_SELL_CONSUMABLE => execute_sell_consumable(state, action_id as usize),
            ACTION_TYPE_REROLL_BOSS => {
                if can_reroll_boss(state) {
                    state.money -= 10;
                    result.action_cost = 10;
                    state.boss_rerolled_this_ante = true;
                    state.roll_upcoming_boss();
                }
            }
            ACTION_TYPE_USE_CONSUMABLE => {
                execute_use_consumable(state, action_id as usize, false);
            }
            ACTION_TYPE_SKIP_BLIND => {
                if state.skip_blind().is_some() {
                    // 遊戲：跳過 Blind 時沒有 Joker 立刻反應（Throwback 的 ×Mult 由跳過次數即時算）
                    state.blinds_skipped += 1;
                    // 遊戲：跳過之後立即型 Tag，再開免費卡包 / Boss Tag
                    super::tag_events::after_skip(state);
                    purge_destroyed_jokers(state);
                }
            }
            _ => {}
        },

        Stage::Blind => {
            execute_blind_stage_logic(state, action_type, action_id, result);
        }

        Stage::PostBlind => {
            match action_type {
                // 遊戲：結算畫面也能賣 Joker、用不需要手牌的消耗品
                ACTION_TYPE_SELL_JOKER => execute_sell_joker(state, action_id as usize, result),
                ACTION_TYPE_SELL_CONSUMABLE => execute_sell_consumable(state, action_id as usize),
                ACTION_TYPE_USE_CONSUMABLE => execute_use_consumable(state, action_id as usize, false),
                _ => execute_post_blind_logic(state, action_type, result),
            }
        }

        Stage::Shop => {
            execute_shop_logic(state, action_type, action_id, result);
        }

        Stage::End(_) => {
            result.done = true;
        }
    }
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
    // Merry Andy：每回合 +3 棄牌
    let merry_count = state.jokers.iter().filter(|j| j.is_active() && j.id == JokerId::Merry).count() as i32;
    discards += 3 * merry_count;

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

    state.plays_left = plays;
    state.discards_left = discards;
    state.score = 0.0;
    state.played_hand_types.clear();
    state.first_hand_type = None;
    // 0.6 power：上一個 Blind 有出牌才接過來（跳過的 Blind / 沒出牌就輸的不蓋掉）
    if state.best_hand_score_blind > 0.0 {
        state.best_hand_score_prev = state.best_hand_score_blind;
    }
    state.best_hand_score_blind = 0.0;
    state.discards_used_this_blind = 0;
    state.hands_played_this_blind = 0;
    state.boss_disabled = false;
    state.boss_triggered = false;
    state.boss_discards_sub = 0;
    if !(next_blind == BlindType::Boss && state.boss_blind == Some(BossBlind::TheNeedle)) {
        state.boss_hands_sub = 0;
    }

    state.update_jokers(JokerId::ChaosTheClown, |j| j.reset_chaos_free_reroll());

    // 0.10：在 smart_consumable_target 開啟時，進盲注前合法拖曳 Blueprint/Brainstorm 複製 Burglar/RiffRaff/Cartomancer，
    // 並確保 Ceremonial 在最右側避免誤吞新買的 Joker
    super::play_best::optimize_joker_order_for_phase(state, super::play_best::JokerPhase::SelectBlind);

    // 遊戲 setting_blind：Madness、Riff-raff、Cartomancer、Ceremonial Dagger、Marble Joker、Chicot（見 joker_events）
    let is_boss_blind = next_blind == BlindType::Boss;
    let start = super::joker_events::setting_blind(state, is_boss_blind);
    let chicot_disables = start.chicot;
    if start.burglars > 0 {
        state.plays_left += 3 * start.burglars;
        state.discards_left = 0;
    }

    // 遊戲 round_start_bonus：Juggle Tag
    super::tag_events::round_start(state);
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
            super::joker_events::playing_cards_added(state, 1);
        } else {
            state.add_cards_to_deck(vec![card]);
        }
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
                            let low = play_mask & ((1u32 << i) - 1);
                            play_mask = low | ((play_mask >> (i + 1)) << i);
                        }
                        state.selected_mask = play_mask;
                        hooked.reverse();
                        let destroyed = super::joker_events::discard(state, &hooked, true);
                        for (i, c) in hooked.into_iter().enumerate() {
                            if !destroyed.contains(&i) {
                                state.discarded.push(c);
                            }
                        }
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
                // 遊戲：出牌時先扣出牌次數（Dusk / Acrobat 看到的是扣過的值）
                state.plays_left -= 1;
                let mut played = Vec::new();
                let mut held = Vec::new();
                for (idx, c) in state.hand.drain(..).enumerate() {
                    if ((play_mask >> idx) & 1) == 1 {
                        played.push(c);
                    } else {
                        held.push(c);
                    }
                }
                state.hand = held;
                state.selected_mask = 0;
                let selected_count = played.len();
                result.cards_played = selected_count as i32;

                let rules = crate::game::poker::PokerRules {
                    four_fingers: state.has_joker(JokerId::FourFingers),
                    shortcut: state.has_joker(JokerId::Shortcut),
                    smeared: state.has_joker(JokerId::Smeared),
                };
                let hand_type_idx = crate::game::poker::evaluate(&played, &rules).hand.to_index();
                result.hand_type_id = hand_type_idx as i32;

                // ---- 遊戲的 debuff_hand（計分前）----
                let boss_now = state.active_boss();
                let psychic_violated = boss_now.map(|b| b.requires_five_cards() && selected_count < 5).unwrap_or(false);
                let eye_violated = boss_now == Some(BossBlind::TheEye) && state.played_hand_types.contains(&hand_type_idx);
                let mouth_violated = boss_now == Some(BossBlind::TheMouth)
                    && state.first_hand_type.map(|h| h != hand_type_idx).unwrap_or(false);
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
                        Some(BossBlind::TheOx) if hand_type_idx == state.ox_hand => {
                            state.money = 0;
                            state.boss_triggered = true;
                        }
                        _ => {}
                    }
                    if boss_now == Some(BossBlind::TheMouth) && state.first_hand_type.is_none() {
                        state.first_hand_type = Some(hand_type_idx);
                    }
                }
                if state.first_hand_type.is_none() && !violated_boss_rule {
                    state.first_hand_type = Some(hand_type_idx);
                }

                // ---- 計分（遊戲 evaluate_play；見 pipeline.rs）----
                let (out, cards_after) = super::pipeline::evaluate_play(state, played, violated_boss_rule);
                if out.chips > 0.0 {
                    result.joker_chip_contrib = (out.joker_chips / out.chips).clamp(0.0, 1.0) as f32;
                }
                if out.add_mult_total > 0.0 {
                    result.joker_mult_contrib = (out.joker_mult / out.add_mult_total).clamp(0.0, 1.0) as f32;
                }
                if out.joker_x > 1.0 {
                    result.joker_xmult_contrib = (out.joker_x.ln() / 4f64.ln()).min(1.0) as f32;
                }
                state.score += out.score;
                if out.score.is_finite() {
                    state.best_hand_score_blind = state.best_hand_score_blind.max(out.score);
                }
                state.hands_played_this_blind += 1;
                state.hands_played_run += 1;
                // 打出的牌：被摧毀的消失，其餘進棄牌堆
                for (k, mut c) in cards_after.into_iter().enumerate() {
                    if out.destroyed.contains(&k) {
                        continue;
                    }
                    c.face_down = false;
                    c.forced = false;
                    state.discarded.push(c);
                }
                purge_destroyed_jokers(state);

                let required = state.required_score();
                if state.score >= required {
                    clear_blind(state, result);
                } else if state.plays_left == 0 {
                    if state.score * 4.0 >= required {
                        if let Some(bones_idx) = state
                            .jokers
                            .iter()
                            .position(|j| j.is_active() && j.id == JokerId::MrBones)
                        {
                            state.jokers.remove(bones_idx);
                            clear_blind(state, result);
                            return;
                        }
                    }
                    state.end_blind_boss_state(false);
                    state.stage = Stage::End(GameEnd::Lose);
                    result.done = true;
                } else {
                    // 補牌（The Serpent / 翻面 / Cerulean Bell / Crimson Heart 都在 draw_to_hand 裡處理）
                    let n = state.draw_count_after_action(state.hand.len());
                    state.draw_to_hand(n);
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
                // 從手牌移出（遊戲：棄牌時清除 Cerulean Bell 的強制選取，抽完牌再選一張）
                let mut kept = Vec::new();
                for (i, mut c) in state.hand.drain(..).enumerate() {
                    if ((mask >> i) & 1) == 0 {
                        c.forced = false;
                        kept.push(c);
                    }
                }
                state.hand = kept;
                state.selected_mask = 0;
                // 紫色封印與棄牌類 Joker；Trading Card 摧毀的牌不進棄牌堆
                let destroyed = super::joker_events::discard(state, &selected_cards, false);
                for (i, mut c) in selected_cards.into_iter().enumerate() {
                    if !destroyed.contains(&i) {
                        c.face_down = false;
                        c.forced = false;
                        state.discarded.push(c);
                    }
                }
                state.discards_left -= 1;
                state.discards_used_this_blind += 1;
                state.draw_after_discard();

                result.hand_type_id = evaluate_active_hand_type_memo(state);
            }
        }

        ACTION_TYPE_SELL_CONSUMABLE => execute_sell_consumable(state, action_id as usize),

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

pub fn execute_use_consumable(state: &mut EnvState, index: usize, in_blind: bool) {
    let used = use_consumable_inner(state, index, in_blind);
    // 遊戲：改花色、改強化（set_base / set_ability）時會重新判定 Boss debuff。
    // 只在真的用掉消耗品時，否則不合法的 USE 會改變狀態（不變式 I5）
    if used && state.stage == Stage::Blind {
        state.refresh_card_debuffs();
    }
}

/// 用第 index 張消耗品；回傳有沒有用成（不能用時什麼都不變）
fn use_consumable_inner(state: &mut EnvState, index: usize, in_blind: bool) -> bool {
    let Some(preview) = state.consumables.items().get(index) else {
        return false;
    };
    if !consumable_usable(preview, state, in_blind) {
        return false;
    }
    let Some(consumable) = state.consumables.use_item(index) else {
        return false;
    };
    state.last_consumable_id = consumable.to_global_index() as i32;

    let auto_selected = state.smart_consumable_target && state.selected_mask == 0 && in_blind;
    if auto_selected {
        super::play_best::prepare_smart_consumable_selection(state, &consumable);
    }

    match &consumable {
        Consumable::Planet(planet_id) => {
            let hand_type_idx = planet_id.hand_type_index();
            state.hand_levels.upgrade(hand_type_idx);
            state.planet_used_hand_types |= 1 << hand_type_idx;

            super::joker_events::consumable_used(state, &consumable, 0);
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

    if auto_selected {
        state.selected_mask = 0;
    }

    purge_destroyed_jokers(state);
    state.sanitize_selection_mask();
    true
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
        // 遊戲：用掉的這張還在（不會再抽到自己）；池不含已持有的（Showman 例外）
        TarotId::TheHighPriestess => {
            for _ in 0..2 {
                state.create_consumable(ConsumableKind::Planet, &[*consumable]);
            }
        }
        TarotId::TheEmperor => {
            for _ in 0..2 {
                state.create_consumable(ConsumableKind::Tarot, &[*consumable]);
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
            // 遊戲：Glass Joker 在「用了 The Hanged Man」時，每張被毀的 Glass +0.75
            let glass = to_destroy
                .iter()
                .filter(|&&i| state.hand.get(i).map(|c| c.enhancement == Enhancement::Glass).unwrap_or(false))
                .count();
            state.destroy_cards_from_hand(&to_destroy);
            super::joker_events::consumable_used(state, consumable, glass);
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
                    {
                        let j = state.create_joker(joker_id);
                        state.add_joker(j);
                    }
                }
            }
        }
        TarotId::TheWheelOfFortune => {
            // 遊戲：1/4（Oops! All 6s 加倍），沒版本的 Joker 隨機一張；Foil 50%、Holo 35%、Poly 15%
            let eligible = editionless_jokers(state);
            let odds = state.probability_normal() / 4.0;
            if !eligible.is_empty() && state.roll() < odds {
                let idx = eligible[state.rng.gen_range(0..eligible.len())];
                state.jokers[idx].edition = state.roll_guaranteed_edition();
            }
        }
        TarotId::TheFool => {
            if let Some(last) = state.last_used_consumable {
                if !state.consumables.is_full() {
                    state.consumables.add(last);
                }
            }
        }
    }

    // 遊戲 set_consumeable_usage：最後一張 Tarot/Planet（The Fool 自己也算，所以不能連用兩張 Fool）
    state.last_used_consumable = Some(*consumable);
}

/// 沒有版本的 Joker（Wheel of Fortune、Ectoplasm、Hex 的對象）
fn editionless_jokers(state: &EnvState) -> Vec<usize> {
    state
        .jokers
        .iter()
        .enumerate()
        .filter(|(_, j)| j.enabled && j.edition == Edition::Base && !j.is_negative)
        .map(|(i, _)| i)
        .collect()
}

fn execute_spectral_effect(state: &mut EnvState, spectral_id: SpectralId, consumable: &Consumable) {
    let selected_indices: Vec<usize> = (0..state.hand.len())
        .filter(|&i| ((state.selected_mask >> i) & 1) == 1)
        .collect();

    match spectral_id {
        SpectralId::BlackHole => {
            state.hand_levels.upgrade_all();
        }
        // 遊戲：隨機摧毀 1 張手牌（不是選的那張），新牌放進手牌，強化隨機（不含 Stone）
        SpectralId::Familiar => {
            state.destroy_one_and_create(&[11, 12, 13], 3);
            state.selected_mask = 0;
        }
        SpectralId::Grim => {
            state.destroy_one_and_create(&[1], 2);
            state.selected_mask = 0;
        }
        SpectralId::Incantation => {
            state.destroy_one_and_create(&[2, 3, 4, 5, 6, 7, 8, 9, 10], 4);
            state.selected_mask = 0;
        }
        SpectralId::Talisman => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Gold);
            }
        }
        SpectralId::Aura => {
            if let Some(&idx) = selected_indices.first() {
                if idx < state.hand.len() {
                    state.hand[idx].edition = state.roll_guaranteed_edition();
                }
            }
        }
        SpectralId::Wraith => {
            if state.jokers.len() < state.effective_joker_slot_limit() {
                if let Some(joker_id) = roll_joker_of_rarity(state, 3) {
                    {
                        let j = state.create_joker(joker_id);
                        state.add_joker(j);
                    }
                }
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
            // 遊戲：沒版本的 Joker 變 Negative；手牌上限 −1、−2、−3…（每用一次多扣 1）
            let eligible = editionless_jokers(state);
            if !eligible.is_empty() {
                let idx = eligible[state.rng.gen_range(0..eligible.len())];
                state.jokers[idx].is_negative = true;
                state.hand_size_modifier -= state.ecto_minus;
                state.ecto_minus += 1;
            }
        }
        SpectralId::Immolate => {
            // 遊戲：隨機 5 張手牌（不看選牌）
            state.immolate_effect();
            state.selected_mask = 0;
        }
        SpectralId::Ankh => {
            // 遊戲：從所有 Joker（含 Eternal）隨機選一張複製，其他非 Eternal 的摧毀；複製品不帶 Negative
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
                    state.add_joker(copied);
                }
            }
        }
        SpectralId::DejaVu => {
            if let Some(&idx) = selected_indices.first() {
                state.add_seals_to_cards(&[idx], Seal::Red);
            }
        }
        SpectralId::Hex => {
            // 遊戲：沒版本的 Joker 隨機一張變 Polychrome，其他非 Eternal 的摧毀
            let eligible = editionless_jokers(state);
            if !eligible.is_empty() {
                let keep_idx = eligible[state.rng.gen_range(0..eligible.len())];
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
            // 遊戲：兩張複製放進手牌
            if let Some(&idx) = selected_indices.first() {
                let c = state.hand[idx];
                state.add_cards_to_hand(vec![c, c]);
            }
        }
        SpectralId::TheSoul => {
            if state.jokers.len() < state.effective_joker_slot_limit() {
                if let Some(joker_id) = roll_joker_of_rarity(state, 4) {
                    {
                        let j = state.create_joker(joker_id);
                        state.add_joker(j);
                    }
                }
            }
        }
    }
    // 遊戲：Spectral 不改「最後一張 Tarot/Planet」（The Fool 用的）
    let _ = consumable;
}

/// 指定稀有度的 Joker（遊戲 create_card 的池：不含已持有的，Showman 例外）
fn roll_joker_of_rarity(state: &mut EnvState, rarity: u8) -> Option<JokerId> {
    let excluded = state.joker_exclusions(&[]);
    let pool: Vec<JokerId> = JokerId::by_rarity(rarity)
        .into_iter()
        .filter(|j| j.is_official() && !excluded.contains(j))
        .collect();
    if pool.is_empty() {
        return Some(JokerId::Joker);
    }
    Some(pool[state.rng.gen_range(0..pool.len())])
}

fn execute_post_blind_logic(
    state: &mut EnvState,
    action_type: i32,
    _result: &mut StepResult,
) {
    if action_type == ACTION_TYPE_CASH_OUT {
        state.money += state.reward;
        state.reward = 0;

        // （Reserved Parking 是計分時手上人頭牌的效果，見 pipeline）
        if state.blind_type == Some(BlindType::Boss) {
            // 遊戲：打過 Boss 就換新的 Voucher（在這家商店之前），下一個 Ante 的 Blind Tag 也重擲
            state.ante_voucher = None;
            state.ante_voucher_bought = false;
            state.blind_tags = [None, None]; // NEXT_ROUND 換 Ante 時重擲（新 Ante 的 Tag 依新 Ante 的 min_ante）
            let mut inv_bonus = 0i64;
            for tag in &mut state.tags {
                if !tag.used && tag.id == TagId::InvestmentTag {
                    tag.used = true;
                    inv_bonus += 25;
                }
            }
            state.money += inv_bonus;
        }

        state.deck.append(&mut state.hand);
        state.deck.append(&mut state.discarded);
        for card in &mut state.deck {
            card.face_down = false;
        }
        state.selected_mask = 0;

        state.stage = Stage::Shop;
        state.refresh_shop();
        super::tag_events::shop_opened(state);
    }
}


/// 打過 Blind（出牌達標、Mr. Bones、或賣 Luchador / Verdant Leaf 停用 Boss 後已達標）：
/// Boss 狀態收尾、回合結束的 Joker 與手上的牌、算獎金，然後手牌進棄牌堆（遊戲 end_round 的
/// draw_from_hand_to_discard：結算畫面時手上沒有牌），進結算畫面
fn clear_blind(state: &mut EnvState, result: &mut StepResult) {
    result.blind_cleared = true;
    let boss_defeated = state.blind_type == Some(BlindType::Boss);
    state.end_blind_boss_state(boss_defeated);
    end_of_round_jokers(state);
    state.reward = state.calc_reward();
    for mut c in state.hand.drain(..) {
        c.face_down = false;
        c.forced = false;
        state.discarded.push(c);
    }
    state.selected_mask = 0;
    state.stage = Stage::PostBlind;
}

/// 回合結束（打過 Blind）時 Joker 的能力，再付 Rental、算 Perishable（遊戲同一個迴圈，見 joker_events::end_of_round）
pub fn end_of_round_jokers(state: &mut EnvState) {
    let boss = state.blind_type == Some(BlindType::Boss);
    // 遊戲 end_round：記下沒用掉的棄牌（Garbage Tag）；Juggle Tag 的 +3 只到這一回合
    state.unused_discards += state.discards_left;
    state.juggle_hand_size = 0;
    super::joker_events::end_of_round(state, boss);
    // 遊戲 end_round：Joker 之後是手上的牌（Gold、Blue Seal，含重觸發），都在結算之前
    super::joker_events::held_cards_end_of_round(state);
    purge_destroyed_jokers(state);
}

/// 版本 Tag（Foil / Holographic / Polychrome / Negative）：下一張沒有版本的商店 Joker 變成該版本並免費。
/// 遊戲在商店建立每張 Joker 時都會試（含 Reroll），所以 Reroll 之後也跑一次
pub(crate) fn apply_edition_tags(state: &mut EnvState) {
    for ti in 0..state.tags.len() {
        if state.tags[ti].used {
            continue;
        }
        let tid = state.tags[ti].id;
        if !matches!(tid, TagId::NegativeTag | TagId::FoilTag | TagId::HolographicTag | TagId::PolychromeTag) {
            continue;
        }
        if let Some(item) =
            state.shop.items.iter_mut().find(|i| i.is_joker() && i.joker.edition == Edition::Base && !i.joker.is_negative)
        {
            match tid {
                TagId::NegativeTag => item.joker.is_negative = true,
                TagId::FoilTag => item.joker.edition = Edition::Foil,
                TagId::HolographicTag => item.joker.edition = Edition::Holographic,
                _ => item.joker.edition = Edition::Polychrome,
            }
            item.cost = 0;
            item.couponed = true;
            state.tags[ti].used = true;
        }
    }
}


/// 打開卡包（遊戲 Card:open）：Hallucination、產生內容；Arcana / Spectral 卡包發一手牌給 Tarot 用
pub fn open_pack(state: &mut EnvState, kind: BoosterPackType, size: PackSize) {
    let pack = BoosterPack::new(kind, size);
    super::joker_events::booster_opened(state);
    let cards = state.roll_pack_contents(kind, pack.size());
    if matches!(kind, BoosterPackType::Arcana | BoosterPackType::Spectral) {
        state.deck.append(&mut state.hand);
        state.deck.append(&mut state.discarded);
        state.deck.shuffle(&mut state.rng);
        let n = state.effective_hand_size();
        state.draw_to_hand(n);
    }
    state.selected_mask = 0;
    state.open_pack = Some(OpenPack { pack_type: kind, pack_size: size, cards, choose_left: pack.choose() });
}

/// 關掉卡包：手牌收回牌組；在選 Blind 的畫面時，Tag 給的下一個卡包接著開
fn close_pack(state: &mut EnvState) {
    state.open_pack = None;
    state.deck.append(&mut state.hand);
    for c in &mut state.deck {
        c.face_down = false;
        c.forced = false;
        c.debuffed = false;
    }
    state.selected_mask = 0;
    if state.stage == Stage::PreBlind {
        super::tag_events::open_next_tag_pack(state);
    }
}

/// 卡包裡第 i 張現在能不能拿：Joker 要有空位；Tarot / Spectral 要能在卡包的手牌上使用
pub fn pack_card_pickable(state: &EnvState, i: usize) -> bool {
    let Some(p) = state.open_pack.as_ref() else { return false };
    match p.cards.get(i) {
        None => false,
        Some(PackCard::Joker(j)) => joker_has_room(state, j),
        Some(PackCard::Playing(_)) => true,
        Some(PackCard::Consumable(c)) => {
            // 遊戲 can_use_consumeable：從卡包用 Emperor / High Priestess / Fool 要有消耗品空位
            // （從消耗品格用的那張會讓出自己的格子，卡包裡的不會）
            let makes_consumable = matches!(
                c,
                Consumable::Tarot(TarotId::TheEmperor | TarotId::TheHighPriestess | TarotId::TheFool)
            );
            (!makes_consumable || !state.consumables.is_full()) && consumable_usable(c, state, !state.hand.is_empty())
        }
    }
}

/// 卡包的動作：選手牌、拿一張、跳過，也能賣 Joker / 消耗品、用消耗品
fn execute_pack_logic(state: &mut EnvState, action_type: i32, action_id: u32, result: &mut StepResult) {
    match action_type {
        ACTION_TYPE_SELECT => {
            // 卡包裡沒有出牌 / 棄牌可以清掉選牌，所以隨時可以重選（遊戲：點牌選取 / 取消）；
            // 沒有手牌時 clamp_selection 回傳 0，什麼都不變
            let mask = crate::game::rules::clamp_selection(action_id, state.hand.len());
            state.selected_mask = mask;
        }
        ACTION_TYPE_PICK_PACK_CARD => {
            let i = action_id as usize;
            if !pack_card_pickable(state, i) {
                return;
            }
            let Some(pack) = state.open_pack.as_mut() else { return };
            let card = pack.cards.remove(i);
            match card {
                PackCard::Consumable(c @ (Consumable::Tarot(_) | Consumable::Spectral(_))) => {
                    // 遊戲：Tarot / Spectral（含 Black Hole）當場在卡包的手牌上使用（不佔消耗品格）
                    let at = state.consumables.add_from_pack(c);
                    let in_hand = !state.hand.is_empty();
                    if !use_consumable_inner(state, at, in_hand) {
                        // 沒用成（pack_card_pickable 已先檢查，理論上不會發生）：不能留在消耗品格
                        state.consumables.use_item(at);
                    }
                    state.selected_mask = 0;
                }
                other => take_from_pack(state, vec![other], 1),
            }
            if let Some(p) = state.open_pack.as_mut() {
                p.choose_left = p.choose_left.saturating_sub(1);
                if p.choose_left == 0 || p.cards.is_empty() {
                    close_pack(state);
                }
            }
            let _ = result;
        }
        ACTION_TYPE_SKIP_PACK => {
            super::joker_events::booster_skipped(state);
            close_pack(state);
        }
        ACTION_TYPE_SELL_JOKER => execute_sell_joker(state, action_id as usize, result),
        ACTION_TYPE_SELL_CONSUMABLE => execute_sell_consumable(state, action_id as usize),
        ACTION_TYPE_USE_CONSUMABLE => {
            let in_hand = !state.hand.is_empty();
            execute_use_consumable(state, action_id as usize, in_hand);
        }
        _ => {}
    }
}

/// 賣消耗品（遊戲：任何時候都能賣；售價 max(1, ⌊價格/2⌋) + Gift Card 加的）
pub fn execute_sell_consumable(state: &mut EnvState, i: usize) {
    if i >= state.consumables.items().len() {
        return;
    }
    let v = state.consumable_sell_value(i);
    state.consumables.use_item(i);
    state.money += v;
    super::joker_events::card_sold(state);
    // （賣消耗品不改變持有的 Joker：商店價格不用重算；商店路徑的指紋比對也會處理）
}

/// 重抽 Boss：Director's Cut 每個 Ante 一次、Retcon 不限次數，每次 $10（遊戲 reroll_boss）
pub fn can_reroll_boss(state: &EnvState) -> bool {
    let v = &state.voucher_effects;
    state.stage == Stage::PreBlind
        && state.open_pack.is_none()
        && (v.has(VoucherId::Retcon) || (v.has(VoucherId::DirectorsCut) && !state.boss_rerolled_this_ante))
        && state.can_afford(10)
}

/// 這張 Joker 放得進來嗎：Joker 格（Negative 自帶一格），不超過觀測格數
pub fn joker_has_room(state: &EnvState, j: &JokerSlot) -> bool {
    state.jokers.len() < (state.effective_joker_slot_limit() + usize::from(j.is_negative)).min(crate::game::JOKER_SLOTS)
}

/// 買這格要有空位：Joker 要有 Joker 格（Negative 自帶一格），消耗品要有消耗品格，撲克牌不用
pub fn shop_item_has_room(state: &EnvState, item: &crate::game::shop::ShopItem) -> bool {
    match &item.other {
        None => joker_has_room(state, &item.joker),
        Some(crate::game::shop::ShopCard::Consumable(_)) => !state.consumables.is_full(),
        Some(crate::game::shop::ShopCard::Playing(_)) => true,
    }
}

/// 把卡包裡的牌交給玩家（PICK_PACK_CARD 的 Planet / Joker / 撲克牌走這裡；Tag 測試也直接用）。
/// Planet / Black Hole 當場使用；Tarot / Spectral 放進消耗品格；Joker 有空位才拿；撲克牌加進牌組
pub fn take_from_pack(state: &mut EnvState, contents: Vec<PackCard>, choose: usize) {
    for item in contents.into_iter().take(choose) {
        let effective_joker_slots = state.effective_joker_slot_limit();
        match item {
            PackCard::Consumable(c @ Consumable::Planet(p)) => {
                let h = p.hand_type_index();
                state.hand_levels.upgrade(h);
                state.planet_used_hand_types |= 1 << h;
                super::joker_events::consumable_used(state, &c, 0);
                state.planets_used_this_run += 1;
                state.last_used_consumable = Some(c);
            }
            PackCard::Consumable(Consumable::Spectral(SpectralId::BlackHole)) => {
                state.hand_levels.upgrade_all();
            }
            PackCard::Consumable(c) => {
                state.consumables.add(c);
            }
            PackCard::Joker(j) => {
                if state.jokers.len() < effective_joker_slots + usize::from(j.is_negative) {
                    state.add_joker(j);
                }
            }
            PackCard::Playing(card) => {
                state.add_cards_to_deck(vec![card]);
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
        super::tag_events::add_tag(state, TagId::DoubleTag);
    }

    if had_ability && sold_joker.id == JokerId::InvisibleJoker && sold_joker.ab.n >= 2 {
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
                copied.ab.n = 0;
            }
            state.add_joker(copied);
        }
    }

    state.money += sell_value;

    // 賣出任何一張牌：Campfire
    super::joker_events::card_sold(state);
    if state.stage == Stage::Shop {
        state.reprice_all();
    }

    if state.stage == Stage::Blind {
        // 持有的 Joker 變了（例如賣掉 Smeared Joker），牌的 debuff 要重算
        state.refresh_card_debuffs();
        let disable = (had_ability && sold_joker.id == JokerId::Luchador)
            || state.active_boss() == Some(BossBlind::Verdant);
        if disable && state.active_boss().is_some() {
            state.disable_boss();
            if state.score >= state.required_score() {
                clear_blind(state, result);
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
    let before = shop_price_fingerprint(state);
    execute_shop_action(state, action_type, action_id, result);
    reprice_if_changed(state, &before);
}

/// 遊戲 set_cost 隨時反映持有的牌（Astronomer 從 Judgement、卡包得到或被 Hex 摧毀也一樣）。
/// 只在商店裡、且動作真的改了東西時重新定價（不合法的動作必須什麼都不變）
fn reprice_if_changed(state: &mut EnvState, before: &ShopPriceFingerprint) {
    if state.stage == Stage::Shop && shop_price_fingerprint(state) != *before {
        state.reprice_all();
    }
}

/// 會影響商店價格的狀態（持有的 Joker、錢、格數…）：變了才重新定價
type ShopPriceFingerprint = (i64, Vec<(JokerId, bool)>, usize, usize, usize, i32);

fn shop_price_fingerprint(s: &EnvState) -> ShopPriceFingerprint {
    let ids: Vec<(JokerId, bool)> = s.jokers.iter().map(|j| (j.id, j.enabled)).collect();
    (s.money, ids, s.consumables.items().len(), s.shop.items.len(), s.shop_packs.len(), s.rerolls_this_run)
}

fn execute_shop_action(
    state: &mut EnvState,
    action_type: i32,
    action_id: u32,
    result: &mut StepResult,
) {
    match action_type {
        ACTION_TYPE_BUY_JOKER => {
            // 商店卡片格（0.3 起也有消耗品與撲克牌）
            let index = action_id as usize;
            if let Some(item) = state.shop.items.get(index) {
                if state.can_afford(item.cost) && shop_item_has_room(state, item) {
                    let cost = item.cost;
                    result.action_cost = cost;
                    state.money -= cost;
                    if let Some(bought) = state.shop.buy(index) {
                        use crate::game::shop::{BoughtKind, ShopCard};
                        state.last_bought = match bought.other {
                            None => {
                                state.last_bought_joker_id = bought.joker.id.to_index() as i32;
                                state.add_joker(bought.joker);
                                BoughtKind::Joker
                            }
                            Some(ShopCard::Consumable(c)) => {
                                state.consumables.add(c);
                                BoughtKind::Consumable
                            }
                            Some(ShopCard::Playing(card)) => {
                                state.add_cards_to_deck(vec![card]);
                                BoughtKind::PlayingCard
                            }
                        };
                        // 遊戲：Astronomer 這類 Joker 進場會讓商店重新定價
                        state.reprice_all();
                    }
                }
            }
        }

        ACTION_TYPE_NEXT_ROUND => {
            // 0.10：離開商店前合法切換 Blueprint/Brainstorm 複製 Perkeo（僅 smart_consumable_target 開啟時）
            super::play_best::optimize_joker_order_for_phase(state, super::play_best::JokerPhase::ShopEnd);
            // 離開商店：Perkeo（可被 Blueprint / Brainstorm 複製）
            super::joker_events::shop_ended(state);

            let current_blind = state.blind_type.unwrap_or(BlindType::Small);
            if current_blind == BlindType::Boss {
                // （Campfire 在打過 Boss 的回合結束時歸 1，見 joker_events::end_of_round）
                if state.advance_ante() {
                    state.blind_type = None;
                    state.boss_blind = None;
                    // HSM-9: 新 Ante 開始即揭示 Boss（advance_ante 之後，Ante 8 會抽 showdown boss）
                    state.roll_upcoming_boss();
                    state.roll_ante_tags();
                    state.stage = Stage::PreBlind;
                    state.round += 1;

                    if state.deck_type == DeckType::Anaglyph {
                        super::tag_events::add_tag(state, TagId::DoubleTag);
                    }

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

                // 遊戲：免費 Reroll 不會讓下一次變貴
                if chaos_free_reroll {
                    state.update_first_joker(JokerId::ChaosTheClown, |j| {
                        j.use_chaos_free_reroll();
                    });
                } else {
                    state.shop.reroll_count += 1;
                }

                state.rerolls_this_run += 1;
                super::joker_events::shop_rerolled(state);
                super::tag_events::store_joker_create(state);
                apply_edition_tags(state);
            }
        }

        ACTION_TYPE_SELL_JOKER => {
            execute_sell_joker(state, action_id as usize, result);
        }

        ACTION_TYPE_SELL_CONSUMABLE => execute_sell_consumable(state, action_id as usize),

        ACTION_TYPE_USE_CONSUMABLE => {
            execute_use_consumable(state, action_id as usize, false);
        }

        ACTION_TYPE_BUY_VOUCHER => {
            if let Some(&voucher_id) = state.shop_vouchers.get(action_id as usize) {
                let cost = state.voucher_effects.apply_discount(voucher_id.cost()).max(1);
                if state.can_afford(cost) && state.voucher_effects.buy(voucher_id) {
                    result.action_cost = cost;
                    state.money -= cost;
                    if Some(voucher_id) == state.ante_voucher {
                        state.ante_voucher_bought = true;
                    }
                    state.shop_vouchers.remove(action_id as usize);
                    state.sync_consumable_capacity();
                    // Hieroglyph / Petroglyph：Ante 立刻 −1（遊戲 ease_ante(-1)）
                    if matches!(voucher_id, VoucherId::Hieroglyph | VoucherId::Petroglyph) {
                        state.ante_shift -= 1;
                    }
                    // 折扣讓所有牌重新定價（遊戲 set_cost）
                    if matches!(voucher_id, VoucherId::ClearanceSale | VoucherId::Liquidation) {
                        state.reprice_all();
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

                    state.shop_packs.remove(index);
                    state.last_bought = crate::game::shop::BoughtKind::Pack;
                    open_pack(state, pack.pack_type, pack.pack_size);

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
        assert_eq!(state.effective_hand_size(), HAND_SIZE); // 8 + 5 → capped at 12
        into_blind(&mut state);
        assert!(state.hand.len() <= HAND_SIZE);
    }

    #[test]
    fn hsm10_jokers_capped_at_observable_slots() {
        let mut state = EnvState::new(5);
        for _ in 0..JOKER_SLOTS {
            let mut j = JokerSlot::new(JokerId::Joker);
            j.is_negative = true;
            state.add_joker(j);
        }
        assert_eq!(state.effective_joker_slot_limit(), JOKER_SLOTS); // 5 + 8 negatives → capped
        state.add_joker(JokerSlot::new(JokerId::Joker));
        state.stage = Stage::Shop;
        execute_step_logic(&mut state, ACTION_TYPE_REROLL, 0, &[]);
        assert!(state.jokers.len() <= JOKER_SLOTS);
    }

    #[test]
    fn hsm10_perkeo_respects_consumable_capacity() {
        let mut state = EnvState::new(5);
        state.stage = Stage::Shop;
        state.blind_type = Some(BlindType::Small);
        state.add_joker(JokerSlot::new(JokerId::Perkeo));
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        execute_step_logic(&mut state, ACTION_TYPE_NEXT_ROUND, 0, &[]);
        assert!(state.consumables.used() <= state.consumables.capacity);
    }

    #[test]
    fn hsm11_empty_hand_in_blind_ends_game_instead_of_deadlock() {
        let mut state = EnvState::new(9);
        into_blind(&mut state);
        state.deck.clear();
        state.discarded.append(&mut state.hand);
        state.consumables.clear();
        let r = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 1, &[]);
        assert!(r.done);
        assert!(matches!(state.stage, Stage::End(GameEnd::Lose)));
    }

    #[test]
    fn hsm12_select_more_than_five_keeps_lowest_five() {
        let mut state = EnvState::new(13);
        into_blind(&mut state);
        assert_eq!(state.hand.len(), crate::game::BASE_HAND_SIZE);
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
