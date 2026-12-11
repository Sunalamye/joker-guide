//! 純函數規則核心：狀態機中最關鍵的計算抽成無副作用的函數，
//! 讓 production 程式碼與 Kani 形式驗證（`#[cfg(kani)]` harness）檢查的是同一份實作。

use super::constants::{HAND_SIZE, JOKER_SLOTS, MAX_SELECTED};

/// 手牌長度對應的合法選牌位元
pub fn valid_hand_bits(hand_len: usize) -> u32 {
    if hand_len == 0 {
        0
    } else {
        let n = hand_len.min(HAND_SIZE) as u32;
        (1u32 << n) - 1
    }
}

/// SELECT 動作參數 → 實際選牌遮罩：只保留合法位元，超過 MAX_SELECTED 張時保留索引最小的 MAX_SELECTED 張
pub fn clamp_selection(action_id: u32, hand_len: usize) -> u32 {
    let mut mask = action_id & valid_hand_bits(hand_len);
    while mask.count_ones() as usize > MAX_SELECTED {
        mask &= !(1u32 << (31 - mask.leading_zeros()));
    }
    mask
}

/// 有效手牌大小：base + modifier，下限 1、上限 HAND_SIZE（飽和運算，不會溢位）
pub fn clamp_hand_size(base: i32, modifier: i32) -> usize {
    (base.saturating_add(modifier).max(1) as usize).min(HAND_SIZE)
}

/// 有效 Joker 槽位：base + voucher（可能為負）+ negative 數，下限 0、上限 JOKER_SLOTS
pub fn clamp_joker_slots(base: usize, voucher_bonus: i32, negative_count: usize) -> usize {
    let total = (base as i64)
        .saturating_add(voucher_bonus as i64)
        .saturating_add(negative_count as i64);
    total.clamp(0, JOKER_SLOTS as i64) as usize
}

/// Blind 階段三個核心動作的合法性（SELECT, PLAY, DISCARD）
pub fn blind_core_actions(hand_len: usize, selected_mask: u32, plays_left: i32, discards_left: i32) -> (bool, bool, bool) {
    let has_hand = hand_len > 0;
    let selection = selected_mask & valid_hand_bits(hand_len);
    let locked = selection != 0;
    let select = has_hand && !locked;
    let play = plays_left > 0 && selection != 0;
    let discard = discards_left > 0 && selection != 0;
    (select, play, discard)
}

/// 52 張牌索引；rank ∈ 1..=13、suit ∈ 0..=3 時保證 < 52
pub fn card_slot(rank: u8, suit: u8) -> Option<usize> {
    if (1..=13).contains(&rank) && suit < 4 {
        Some(suit as usize * 13 + (rank as usize - 1))
    } else {
        None
    }
}

// ============================================================================
// Kani 形式驗證（`cargo kani`）：對所有輸入成立，而非抽樣
// ============================================================================
#[cfg(kani)]
mod proofs {
    use super::*;

    /// K1：任何 action_id、任何手牌長度，選牌結果 ⊆ 手牌、≤ 5 張，且只要有合法位元就不會變成 0
    #[kani::proof]
    #[kani::unwind(34)]
    fn k1_clamp_selection_is_sound() {
        let action_id: u32 = kani::any();
        let hand_len: usize = kani::any();
        kani::assume(hand_len <= 64);
        let m = clamp_selection(action_id, hand_len);
        assert!(m & !valid_hand_bits(hand_len) == 0);
        assert!(m.count_ones() as usize <= MAX_SELECTED);
        assert!((action_id & valid_hand_bits(hand_len) == 0) == (m == 0));
        // 冪等：再 clamp 一次不變
        assert!(clamp_selection(m, hand_len) == m);
        // 保留的是原本選中的牌
        assert!(m & !action_id == 0);
    }

    /// K2：手牌大小永遠在 [1, HAND_SIZE]，任何 i32 modifier 都不溢位
    #[kani::proof]
    fn k2_hand_size_bounded() {
        let base: i32 = kani::any();
        let modifier: i32 = kani::any();
        let n = clamp_hand_size(base, modifier);
        assert!(n >= 1 && n <= HAND_SIZE);
    }

    /// K3：Joker 槽位永遠在 [0, JOKER_SLOTS]，負的 voucher bonus 不會 wrap 成巨大值
    #[kani::proof]
    fn k3_joker_slots_bounded() {
        let base: usize = kani::any();
        let bonus: i32 = kani::any();
        let neg: usize = kani::any();
        let n = clamp_joker_slots(base, bonus, neg);
        assert!(n <= JOKER_SLOTS);
    }

    /// K4：Blind 核心動作 —— 選牌鎖定互斥、出牌一定有選牌，且「有手牌 + 有出牌次數」時永不死鎖
    #[kani::proof]
    #[kani::unwind(34)]
    fn k4_blind_actions_lock_and_liveness() {
        let hand_len: usize = kani::any();
        let sel: u32 = kani::any();
        let plays: i32 = kani::any();
        let discards: i32 = kani::any();
        kani::assume(hand_len <= HAND_SIZE);
        let (select, play, discard) = blind_core_actions(hand_len, sel, plays, discards);
        assert!(!(select && (play || discard)), "SELECT 與提交動作互斥");
        if play || discard {
            assert!(sel & valid_hand_bits(hand_len) != 0);
        }
        if hand_len > 0 && plays > 0 {
            assert!(select || play, "有手牌且有出牌次數時一定能推進");
        }
        // 從「可 SELECT」出發，任何非空選牌之後一定可以 PLAY（兩步內推進）
        if select && plays > 0 {
            let id: u32 = kani::any();
            let m = clamp_selection(id, hand_len);
            if m != 0 {
                let (s2, p2, _) = blind_core_actions(hand_len, m, plays, discards);
                assert!(!s2 && p2);
            }
        }
    }

    /// K5：牌索引在合法 rank/suit 下必定 < 52，非法 rank/suit 一律拒絕
    #[kani::proof]
    fn k5_card_slot_in_bounds() {
        let rank: u8 = kani::any();
        let suit: u8 = kani::any();
        match card_slot(rank, suit) {
            Some(i) => assert!(i < 52 && (1..=13).contains(&rank) && suit < 4),
            None => assert!(!(1..=13).contains(&rank) || suit >= 4),
        }
    }
}
