//! Observation 構建
//!
//! 構建完整的遊戲狀態觀察向量，包含：
//! - 標量特徵（分數、金幣、回合等）
//! - 手牌選擇狀態
//! - 手牌特徵
//! - 牌型 one-hot
//! - 牌組剩餘計數
//! - Joker 特徵（ID one-hot + 狀態）
//! - 商店特徵
//! - Boss Blind one-hot
//! - Deck 類型 one-hot
//! - Stake 類型 one-hot
//! - Voucher 擁有狀態
//! - 消耗品槽位
//! - Tag 計數

use crate::proto::Tensor;

use super::scoring::build_selected_hand;
use super::state::EnvState;
use crate::game::{
    card_index, score_hand, HandId, Stage, BOSS_BLIND_COUNT, CARD_FEATURES, CONSUMABLE_FEATURES,
    CONSUMABLE_SLOT_COUNT, DECK_FEATURES, DECK_TYPE_FEATURES, DISCARDS_PER_BLIND, HAND_SIZE,
    HAND_TYPE_COUNT, JOKER_ID_SIZE, JOKER_SINGLE_FEATURES, JOKER_SLOTS, MAX_STEPS, OBS_SIZE,
    PLAYS_PER_BLIND, SCALAR_COUNT, SHOP_JOKER_COUNT, STAKE_FEATURES, TAG_FEATURES,
    VOUCHER_FEATURES,
};

/// 從遊戲狀態構建 observation tensor
pub fn observation_from_state(state: &EnvState) -> Tensor {
    let mut data = Vec::with_capacity(OBS_SIZE as usize);

    let mut scalars = [0f32; SCALAR_COUNT];
    write_scalars(state, &mut scalars);
    data.extend_from_slice(&scalars);

    assert_eq!(data.len(), SCALAR_COUNT, "Scalar count mismatch");

    // ============================================================================
    // Selection mask (8)
    // ============================================================================
    for idx in 0..HAND_SIZE {
        let selected = ((state.selected_mask >> idx) & 1) == 1;
        data.push(if selected { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Hand features (8 * 21 = 168)
    // ============================================================================
    for idx in 0..HAND_SIZE {
        if let Some(card) = state.hand.get(idx).filter(|c| c.face_down) {
            // 面朝下：遊戲裡看不到點數、花色、強化（只知道有一張面朝下的牌）
            let _ = card;
            data.extend(std::iter::repeat(0.0).take(CARD_FEATURES - 1));
            data.push(1.0);
        } else if let Some(card) = state.hand.get(idx) {
            // Rank one-hot (13)
            for r in 0..13 {
                data.push(if r == (card.rank - 1) as usize {
                    1.0
                } else {
                    0.0
                });
            }
            // Suit one-hot (4)
            for s in 0..4 {
                data.push(if s == card.suit as usize { 1.0 } else { 0.0 });
            }
            // Enhancement, Seal, Edition, Face down (4)
            data.push(card.enhancement.to_int() as f32 / 8.0);
            data.push(card.seal.to_int() as f32 / 4.0);
            data.push(card.edition.to_int() as f32 / 4.0);
            data.push(if card.face_down { 1.0 } else { 0.0 });
        } else {
            data.extend(std::iter::repeat(0.0).take(CARD_FEATURES));
        }
    }

    // ============================================================================
    // Hand type one-hot (13)
    // ============================================================================
    let selected_hand = build_selected_hand(&state.hand, state.selected_mask);
    // 選到面朝下的牌時遊戲顯示 "????"：觀測給 High Card，不洩漏
    let hand_id = if selected_hand.is_empty() || selected_hand.iter().any(|c| c.face_down) {
        HandId::HighCard
    } else {
        score_hand(&selected_hand).id
    };
    let ht_index = hand_id.to_index();
    for idx in 0..HAND_TYPE_COUNT {
        data.push(if idx == ht_index { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Deck counts (52)
    // ============================================================================
    let mut deck_counts = [0.0f32; DECK_FEATURES];
    for card in &state.deck {
        let index = card_index(*card);
        deck_counts[index] += 1.0;
    }
    // Normalize by max possible count
    for count in &mut deck_counts {
        *count /= 4.0; // Max 4 of each card normally
    }
    data.extend(deck_counts);

    // ============================================================================
    // Joker features (5 * 167 = 835)
    // ID one-hot (164) + enabled (1) + eternal (1) + negative (1)
    // ============================================================================
    for slot in 0..JOKER_SLOTS {
        if let Some(joker) = state.jokers.get(slot).filter(|j| j.face_down) {
            // Amber Acorn 翻面：看不到是哪張，只知道槽位有 Joker
            let _ = joker;
            data.extend(std::iter::repeat(0.0).take(JOKER_ID_SIZE));
            data.push(1.0);
            data.push(0.0);
            data.push(0.0);
        } else if let Some(joker) = state.jokers.get(slot) {
            // Joker ID one-hot (164)
            let joker_idx = joker.id.to_index();
            for i in 0..JOKER_ID_SIZE {
                data.push(if i == joker_idx { 1.0 } else { 0.0 });
            }
            // Enabled flag
            data.push(if joker.is_active() { 1.0 } else { 0.0 });
            // Eternal flag
            data.push(if joker.is_eternal { 1.0 } else { 0.0 });
            // Negative flag
            data.push(if joker.is_negative { 1.0 } else { 0.0 });
        } else {
            // Empty slot: all zeros
            data.extend(std::iter::repeat(0.0).take(JOKER_SINGLE_FEATURES));
        }
    }

    // ============================================================================
    // Shop features (2 * 165 = 330)
    // ID one-hot (164) + cost (1)
    // ============================================================================
    for slot in 0..SHOP_JOKER_COUNT {
        if let Some(item) = state.shop.items.get(slot) {
            // Joker ID one-hot (164)
            let joker_idx = item.joker.id.to_index();
            for i in 0..JOKER_ID_SIZE {
                data.push(if i == joker_idx { 1.0 } else { 0.0 });
            }
            // Normalized cost
            data.push(item.cost as f32 / 20.0);
        } else {
            // Empty slot
            data.extend(std::iter::repeat(0.0).take(JOKER_ID_SIZE + 1));
        }
    }

    // ============================================================================
    // Boss Blind one-hot (27)
    // ============================================================================
    // HSM-9: 顯示本 Ante 的 Boss（含尚未進入 Boss Blind 時），讓 agent 能在商店提前準備
    let boss_idx = state.visible_boss().map(|b| b.to_int() as usize);
    for i in 0..BOSS_BLIND_COUNT {
        data.push(if boss_idx == Some(i) { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Deck type one-hot (16)
    // ============================================================================
    let deck_idx = state.deck_type.to_index();
    for i in 0..DECK_TYPE_FEATURES {
        data.push(if i == deck_idx { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Stake one-hot (8)
    // ============================================================================
    let stake_idx = state.stake.to_index();
    for i in 0..STAKE_FEATURES {
        data.push(if i == stake_idx { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Voucher ownership flags (36)
    // ============================================================================
    for i in 0..VOUCHER_FEATURES {
        let owned = state
            .voucher_effects
            .owned
            .iter()
            .any(|v| v.to_index() == i);
        data.push(if owned { 1.0 } else { 0.0 });
    }

    // ============================================================================
    // Consumable slots (2 * 52 = 104)
    // Global index one-hot for each slot
    // ============================================================================
    for slot in 0..CONSUMABLE_SLOT_COUNT {
        if let Some(consumable) = state.consumables.items.get(slot) {
            let global_idx = consumable.to_global_index();
            for i in 0..CONSUMABLE_FEATURES {
                data.push(if i == global_idx { 1.0 } else { 0.0 });
            }
        } else {
            // Empty slot
            data.extend(std::iter::repeat(0.0).take(CONSUMABLE_FEATURES));
        }
    }

    // ============================================================================
    // Tag counts (25)
    // Count of each tag type
    // ============================================================================
    let mut tag_counts = [0.0f32; TAG_FEATURES];
    for tag in &state.tags {
        let idx = tag.id.to_index();
        if idx < TAG_FEATURES {
            tag_counts[idx] += 1.0;
        }
    }
    // Normalize
    for count in &mut tag_counts {
        *count = (*count).min(5.0) / 5.0;
    }
    data.extend(tag_counts);

    // ============================================================================
    // Verify size and return
    // ============================================================================
    // Pad if needed (should not be necessary if OBS_SIZE is correct)
    while data.len() < OBS_SIZE as usize {
        data.push(0.0);
    }

    // Truncate if too large (debug safety)
    if data.len() > OBS_SIZE as usize {
        eprintln!(
            "WARNING: Observation size {} exceeds OBS_SIZE {}, truncating",
            data.len(),
            OBS_SIZE
        );
        data.truncate(OBS_SIZE as usize);
    }

    Tensor {
        data,
        shape: vec![OBS_SIZE],
    }
}

/// 32 個標量特徵（完整觀測與緊湊觀測共用，確保兩者逐位元相同）
#[inline]
fn write_scalars(state: &EnvState, out: &mut [f32; SCALAR_COUNT]) {
    let mut k = 0usize;
    let mut push = |v: f32| {
        out[k] = v;
        k += 1;
    };
    let required = state.required_score().max(1.0);

    // ============================================================================
    // Scalars (32)
    // ============================================================================
    // 0: 分數進度（目標無限大時為 0）
    push(if required.is_finite() { (state.score / required) as f32 } else { 0.0 });
    push(state.ante_num() as f32 / 8.0); // 1: Ante 進度（遊戲的 Ante 數字，Hieroglyph 可以讓它變小）
    push(state.blind_type.map(|b| b.to_int()).unwrap_or(-1) as f32 / 2.0); // 2: Blind 類型
    push(
        match state.stage {
            // 3: 遊戲階段
            Stage::PreBlind => 0.0,
            Stage::Blind => 1.0,
            Stage::PostBlind => 2.0,
            Stage::Shop => 3.0,
            Stage::End(_) => 4.0,
        } / 4.0,
    );
    push(state.plays_left as f32 / PLAYS_PER_BLIND as f32); // 4: 剩餘出牌
    push(state.discards_left as f32 / DISCARDS_PER_BLIND as f32); // 5: 剩餘棄牌
    push(state.money as f32 / 100.0); // 6: 金幣
    push(state.reward as f32 / 20.0); // 7: 待領獎勵
    push(state.deck.len() as f32 / 52.0); // 8: 牌組剩餘比例
    push(state.jokers.len() as f32 / state.joker_slot_limit.max(1) as f32); // 9: Joker 使用率
    push(state.round as f32 / 24.0); // 10: 回合進度
    push(state.episode_step as f32 / MAX_STEPS as f32); // 11: 步數進度
    push(
        state
            .visible_boss()
            .map(|b| b.to_int() as f32 / BOSS_BLIND_COUNT as f32)
            .unwrap_or(-0.1),
    ); // 12: Boss Blind
    push(state.consumables.items.len() as f32 / state.consumables.capacity.max(1) as f32); // 13: 消耗品使用率
    push(state.voucher_effects.owned.len() as f32 / VOUCHER_FEATURES as f32); // 14: Voucher 進度
                                                                                   // 15-27: 13 種牌型等級
    for hand_type in 0..HAND_TYPE_COUNT {
        push(state.hand_levels.get(hand_type) as f32 / 10.0);
    }
    push(state.tags.len() as f32 / 10.0); // 28: Tag 數量
    push(if state.endless_mode { 1.0 } else { 0.0 }); // 29: 無盡模式
    push(state.endless_ante as f32 / 10.0); // 30: 無盡模式額外 Ante
    push(state.current_reroll_cost() as f32 / 20.0); // 31: 當前 Reroll 費用

    debug_assert_eq!(k, SCALAR_COUNT, "Scalar count mismatch");
}

// ============================================================================
// 單元測試
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::state::EnvState;

    #[test]
    fn test_observation_size() {
        let state = EnvState::new(42);
        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);
        assert_eq!(obs.shape, vec![OBS_SIZE]);
    }

    #[test]
    fn test_observation_with_jokers() {
        use crate::game::{JokerId, JokerSlot};

        let mut state = EnvState::new(42);
        state.jokers.push(JokerSlot::new(JokerId::Joker));
        state.jokers.push(JokerSlot::new(JokerId::GreedyJoker));

        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);
    }

    #[test]
    fn test_observation_with_consumables() {
        use crate::game::{Consumable, TarotId};

        let mut state = EnvState::new(42);
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));

        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);
    }

    #[test]
    fn test_observation_with_vouchers() {
        use crate::game::VoucherId;

        let mut state = EnvState::new(42);
        state.voucher_effects.buy(VoucherId::Grabber);

        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);

        // Check Grabber flag is set (index 6 in voucher section)
        // Voucher section starts after consumables
    }

    #[test]
    fn test_observation_with_config() {
        use crate::game::{DeckType, Stake};

        let state = EnvState::new_with_config(42, DeckType::Red, Stake::Gold);
        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);

        // Verify deck_type and stake are encoded
        assert_eq!(state.deck_type, DeckType::Red);
        assert_eq!(state.stake, Stake::Gold);
    }

    #[test]
    fn test_observation_encodes_high_id_jokers() {
        use crate::game::{shop::ShopItem, JokerId, JokerSlot, HAND_FEATURES, HAND_TYPE_COUNT, DECK_FEATURES, SCALAR_COUNT, SELECTION_FEATURES};

        let mut state = EnvState::new(42);
        state.jokers.push(JokerSlot::new(JokerId::MarbleJoker));   // index 150
        state.jokers.push(JokerSlot::new(JokerId::Hallucination)); // index 163
        state.shop.items.clear();
        state.shop.items.push(ShopItem::new(JokerId::BurntJoker, 8)); // index 156

        let obs = observation_from_state(&state);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);

        let joker_offset = SCALAR_COUNT + SELECTION_FEATURES + HAND_FEATURES + HAND_TYPE_COUNT + DECK_FEATURES;
        assert_eq!(obs.data[joker_offset + 150], 1.0);
        assert_eq!(obs.data[joker_offset + JOKER_SINGLE_FEATURES + 163], 1.0);

        let shop_offset = joker_offset + JOKER_SLOTS * JOKER_SINGLE_FEATURES;
        assert_eq!(obs.data[shop_offset + 156], 1.0);
        assert!((obs.data[shop_offset + JOKER_ID_SIZE] - 8.0 / 20.0).abs() < 1e-6);
    }
}

// ============================================================================
// 緊湊觀測（B4）：one-hot → ID（0 = 空），其餘數值原樣保留。
// 由完整觀測壓縮而來（單一真實來源），decode(compact) == observation_from_state 由性質測試保證。
// ============================================================================
pub const COMPACT_CARD: usize = 6; // rank_id, suit_id, enhancement, seal, edition, face_down
pub const COMPACT_RAW: usize = SCALAR_COUNT
    + HAND_SIZE
    + HAND_SIZE * COMPACT_CARD
    + 1 // hand_type id
    + DECK_FEATURES
    + JOKER_SLOTS * 4 // id + enabled/eternal/negative
    + SHOP_JOKER_COUNT * 2 // id + cost
    + 3 // boss, deck_type, stake ids
    + VOUCHER_FEATURES
    + CONSUMABLE_SLOT_COUNT
    + TAG_FEATURES;
/// 對齊到 8 的倍數（Tensor Core 友善）
pub const COMPACT_OBS_SIZE: usize = (COMPACT_RAW + 7) / 8 * 8;

/// one-hot 區段 → id+1（全 0 則為 0）
fn onehot_id(seg: &[f32]) -> f32 {
    match seg.iter().position(|&v| v > 0.5) {
        Some(i) => (i + 1) as f32,
        None => 0.0,
    }
}

/// 完整觀測 → 緊湊觀測
pub fn compress_observation(full: &[f32], out: &mut [f32]) {
    debug_assert_eq!(full.len(), OBS_SIZE as usize);
    debug_assert_eq!(out.len(), COMPACT_OBS_SIZE);
    let mut i = 0usize; // full 游標
    let mut o = 0usize; // out 游標
    let copy = |n: usize, i: &mut usize, o: &mut usize, out: &mut [f32]| {
        out[*o..*o + n].copy_from_slice(&full[*i..*i + n]);
        *i += n;
        *o += n;
    };
    copy(SCALAR_COUNT + HAND_SIZE, &mut i, &mut o, out);
    for _ in 0..HAND_SIZE {
        out[o] = onehot_id(&full[i..i + 13]);
        out[o + 1] = onehot_id(&full[i + 13..i + 17]);
        out[o + 2..o + 6].copy_from_slice(&full[i + 17..i + 21]);
        i += CARD_FEATURES;
        o += COMPACT_CARD;
    }
    out[o] = onehot_id(&full[i..i + HAND_TYPE_COUNT]);
    i += HAND_TYPE_COUNT;
    o += 1;
    copy(DECK_FEATURES, &mut i, &mut o, out);
    for _ in 0..JOKER_SLOTS {
        out[o] = onehot_id(&full[i..i + JOKER_ID_SIZE]);
        out[o + 1..o + 4].copy_from_slice(&full[i + JOKER_ID_SIZE..i + JOKER_ID_SIZE + 3]);
        i += JOKER_SINGLE_FEATURES;
        o += 4;
    }
    for _ in 0..SHOP_JOKER_COUNT {
        out[o] = onehot_id(&full[i..i + JOKER_ID_SIZE]);
        out[o + 1] = full[i + JOKER_ID_SIZE];
        i += JOKER_ID_SIZE + 1;
        o += 2;
    }
    for n in [BOSS_BLIND_COUNT, DECK_TYPE_FEATURES, STAKE_FEATURES] {
        out[o] = onehot_id(&full[i..i + n]);
        i += n;
        o += 1;
    }
    copy(VOUCHER_FEATURES, &mut i, &mut o, out);
    for _ in 0..CONSUMABLE_SLOT_COUNT {
        out[o] = onehot_id(&full[i..i + CONSUMABLE_FEATURES]);
        i += CONSUMABLE_FEATURES;
        o += 1;
    }
    copy(TAG_FEATURES, &mut i, &mut o, out);
    debug_assert_eq!(i, OBS_SIZE as usize);
    debug_assert_eq!(o, COMPACT_RAW);
    for v in &mut out[o..] {
        *v = 0.0;
    }
}

/// 緊湊觀測 → 完整觀測（測試 / 除錯用；訓練時在 GPU 端直接用 ID）
pub fn decompress_observation(c: &[f32]) -> Vec<f32> {
    let mut full = Vec::with_capacity(OBS_SIZE as usize);
    let onehot = |full: &mut Vec<f32>, id: f32, n: usize| {
        let id = id as usize;
        for k in 0..n {
            full.push(if id > 0 && k == id - 1 { 1.0 } else { 0.0 });
        }
    };
    let mut o = 0usize;
    full.extend_from_slice(&c[o..o + SCALAR_COUNT + HAND_SIZE]);
    o += SCALAR_COUNT + HAND_SIZE;
    for _ in 0..HAND_SIZE {
        onehot(&mut full, c[o], 13);
        onehot(&mut full, c[o + 1], 4);
        full.extend_from_slice(&c[o + 2..o + 6]);
        o += COMPACT_CARD;
    }
    onehot(&mut full, c[o], HAND_TYPE_COUNT);
    o += 1;
    full.extend_from_slice(&c[o..o + DECK_FEATURES]);
    o += DECK_FEATURES;
    for _ in 0..JOKER_SLOTS {
        onehot(&mut full, c[o], JOKER_ID_SIZE);
        full.extend_from_slice(&c[o + 1..o + 4]);
        o += 4;
    }
    for _ in 0..SHOP_JOKER_COUNT {
        onehot(&mut full, c[o], JOKER_ID_SIZE);
        full.push(c[o + 1]);
        o += 2;
    }
    for n in [BOSS_BLIND_COUNT, DECK_TYPE_FEATURES, STAKE_FEATURES] {
        onehot(&mut full, c[o], n);
        o += 1;
    }
    full.extend_from_slice(&c[o..o + VOUCHER_FEATURES]);
    o += VOUCHER_FEATURES;
    for _ in 0..CONSUMABLE_SLOT_COUNT {
        onehot(&mut full, c[o], CONSUMABLE_FEATURES);
        o += 1;
    }
    full.extend_from_slice(&c[o..o + TAG_FEATURES]);
    full
}

#[inline]
fn id_or_zero(idx: usize, n: usize) -> f32 {
    if idx < n {
        (idx + 1) as f32
    } else {
        0.0
    }
}

/// 直接從狀態寫出緊湊觀測（不經過 1654 維完整向量；PyO3 熱路徑用）。
/// 與 `compress_observation(observation_from_state(s))` 逐位元相同（性質測試 compact_direct_matches_compress）。
pub fn write_compact_observation(state: &EnvState, out: &mut [f32]) {
    debug_assert_eq!(out.len(), COMPACT_OBS_SIZE);
    let mut scalars = [0f32; SCALAR_COUNT];
    write_scalars(state, &mut scalars);
    out[..SCALAR_COUNT].copy_from_slice(&scalars);
    let mut o = SCALAR_COUNT;
    for idx in 0..HAND_SIZE {
        out[o + idx] = if ((state.selected_mask >> idx) & 1) == 1 { 1.0 } else { 0.0 };
    }
    o += HAND_SIZE;
    for idx in 0..HAND_SIZE {
        if state.hand.get(idx).map(|c| c.face_down).unwrap_or(false) {
            out[o..o + COMPACT_CARD].fill(0.0);
            out[o + 5] = 1.0;
        } else if let Some(card) = state.hand.get(idx) {
            out[o] = if (1..=13).contains(&card.rank) { card.rank as f32 } else { 0.0 };
            out[o + 1] = id_or_zero(card.suit as usize, 4);
            out[o + 2] = card.enhancement.to_int() as f32 / 8.0;
            out[o + 3] = card.seal.to_int() as f32 / 4.0;
            out[o + 4] = card.edition.to_int() as f32 / 4.0;
            out[o + 5] = if card.face_down { 1.0 } else { 0.0 };
        } else {
            out[o..o + COMPACT_CARD].fill(0.0);
        }
        o += COMPACT_CARD;
    }
    let selected_hand = build_selected_hand(&state.hand, state.selected_mask);
    let hand_id = if selected_hand.is_empty() || selected_hand.iter().any(|c| c.face_down) {
        HandId::HighCard
    } else {
        score_hand(&selected_hand).id
    };
    out[o] = id_or_zero(hand_id.to_index(), HAND_TYPE_COUNT);
    o += 1;
    let deck = &mut out[o..o + DECK_FEATURES];
    deck.fill(0.0);
    for card in &state.deck {
        deck[card_index(*card)] += 1.0;
    }
    for c in deck.iter_mut() {
        *c /= 4.0;
    }
    o += DECK_FEATURES;
    for slot in 0..JOKER_SLOTS {
        if state.jokers.get(slot).map(|j| j.face_down).unwrap_or(false) {
            out[o..o + 4].fill(0.0);
            out[o + 1] = 1.0;
        } else if let Some(j) = state.jokers.get(slot) {
            out[o] = id_or_zero(j.id.to_index(), JOKER_ID_SIZE);
            out[o + 1] = if j.is_active() { 1.0 } else { 0.0 };
            out[o + 2] = if j.is_eternal { 1.0 } else { 0.0 };
            out[o + 3] = if j.is_negative { 1.0 } else { 0.0 };
        } else {
            out[o..o + 4].fill(0.0);
        }
        o += 4;
    }
    for slot in 0..SHOP_JOKER_COUNT {
        if let Some(item) = state.shop.items.get(slot) {
            out[o] = id_or_zero(item.joker.id.to_index(), JOKER_ID_SIZE);
            out[o + 1] = item.cost as f32 / 20.0;
        } else {
            out[o] = 0.0;
            out[o + 1] = 0.0;
        }
        o += 2;
    }
    out[o] = state.visible_boss().map(|b| id_or_zero(b.to_int() as usize, BOSS_BLIND_COUNT)).unwrap_or(0.0);
    out[o + 1] = id_or_zero(state.deck_type.to_index(), DECK_TYPE_FEATURES);
    out[o + 2] = id_or_zero(state.stake.to_index(), STAKE_FEATURES);
    o += 3;
    let vouchers = &mut out[o..o + VOUCHER_FEATURES];
    vouchers.fill(0.0);
    for v in &state.voucher_effects.owned {
        let i = v.to_index();
        if i < VOUCHER_FEATURES {
            vouchers[i] = 1.0;
        }
    }
    o += VOUCHER_FEATURES;
    for slot in 0..CONSUMABLE_SLOT_COUNT {
        out[o] = state
            .consumables
            .items
            .get(slot)
            .map(|c| id_or_zero(c.to_global_index(), CONSUMABLE_FEATURES))
            .unwrap_or(0.0);
        o += 1;
    }
    let mut tag_counts = [0.0f32; TAG_FEATURES];
    for tag in &state.tags {
        let idx = tag.id.to_index();
        if idx < TAG_FEATURES {
            tag_counts[idx] += 1.0;
        }
    }
    for (dst, c) in out[o..o + TAG_FEATURES].iter_mut().zip(tag_counts) {
        *dst = c.min(5.0) / 5.0;
    }
    o += TAG_FEATURES;
    debug_assert_eq!(o, COMPACT_RAW);
    out[o..].fill(0.0);
}
