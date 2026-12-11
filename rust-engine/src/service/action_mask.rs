//! Action Mask 構建

use crate::proto::Tensor;

use super::state::EnvState;
use crate::game::{
    BlindType, BossBlind, Consumable, SpectralId, Stage, TarotId, ACTION_MASK_SIZE,
    ACTION_TYPE_COUNT, CONSUMABLE_SLOT_COUNT, HAND_SIZE, JOKER_SLOTS, SHOP_JOKER_COUNT,
    SHOP_PACK_COUNT, SHOP_VOUCHER_COUNT,
};

/// 判斷消耗品是否可在商店（無手牌狀態）直接使用
pub fn consumable_usable_in_shop(c: &Consumable, state: &EnvState) -> bool {
    match c {
        Consumable::Planet(_) => true,
        Consumable::Tarot(tid) => match tid {
            TarotId::TheHermit
            | TarotId::Temperance
            | TarotId::TheHighPriestess
            | TarotId::TheEmperor => true,
            TarotId::Judgement => state.jokers.len() < state.effective_joker_slot_limit(),
            TarotId::TheWheelOfFortune => state.jokers.iter().any(|j| j.enabled),
            TarotId::TheFool => state.last_used_consumable.is_some(),
            _ => false, // 其餘強化牌需在 Blind 階段選中手牌使用
        },
        Consumable::Spectral(sid) => match sid {
            SpectralId::BlackHole | SpectralId::Wraith => true,
            SpectralId::TheSoul => state.jokers.len() < state.effective_joker_slot_limit(),
            SpectralId::Ectoplasm => state.jokers.iter().any(|j| j.enabled && !j.is_negative),
            SpectralId::Ankh | SpectralId::Hex => state.jokers.iter().any(|j| j.enabled),
            _ => false,
        },
    }
}

/// 判斷消耗品是否可在 Blind 階段使用（選牌型 Tarot/Spectral 需先選中足夠手牌）
pub fn consumable_usable_in_blind(c: &Consumable, state: &EnvState) -> bool {
    let selected_count = (0..state.hand.len())
        .filter(|&i| ((state.selected_mask >> i) & 1) == 1)
        .count();
    match c {
        Consumable::Planet(_) => true,
        Consumable::Tarot(tid) => match tid {
            TarotId::TheHermit
            | TarotId::Temperance
            | TarotId::TheHighPriestess
            | TarotId::TheEmperor => true,
            TarotId::Judgement => state.jokers.len() < state.effective_joker_slot_limit(),
            TarotId::TheWheelOfFortune => state.jokers.iter().any(|j| j.enabled),
            TarotId::TheFool => state.last_used_consumable.is_some(),
            TarotId::Death => selected_count >= 2,
            _ => selected_count >= 1 && selected_count <= 3,
        },
        Consumable::Spectral(sid) => match sid {
            SpectralId::BlackHole | SpectralId::Wraith => true,
            SpectralId::Sigil | SpectralId::Ouija => !state.hand.is_empty(),
            SpectralId::TheSoul => state.jokers.len() < state.effective_joker_slot_limit(),
            SpectralId::Ectoplasm => state.jokers.iter().any(|j| j.enabled && !j.is_negative),
            SpectralId::Ankh | SpectralId::Hex => state.jokers.iter().any(|j| j.enabled),
            SpectralId::Immolate => !state.hand.is_empty(),
            _ => selected_count >= 1,
        },
    }
}

/// 從遊戲狀態構建 action mask tensor
pub fn action_mask_from_state(state: &EnvState, done: bool) -> Tensor {
    let mut data = vec![0.0; ACTION_MASK_SIZE as usize];

    if done {
        return Tensor {
            data,
            shape: vec![ACTION_MASK_SIZE],
        };
    }

    let mut offset = 0;

    let in_blind = state.stage == Stage::Blind;
    let in_pre_blind = state.stage == Stage::PreBlind;
    let in_post_blind = state.stage == Stage::PostBlind;
    let in_shop = state.stage == Stage::Shop;

    // 下一個即將挑戰的關卡（Small / Big 可跳過；Boss 嚴禁跳過）
    let upcoming_blind = state.next_blind();
    let can_skip = in_pre_blind && upcoming_blind != BlindType::Boss;

    // 形式驗證：game::rules::proofs::k4_blind_actions_lock_and_liveness
    let (core_select, core_play, core_discard) = crate::game::rules::blind_core_actions(
        state.hand.len(),
        state.selected_mask,
        state.plays_left,
        state.discards_left,
    );
    let valid_hand_mask = state.selected_mask & crate::game::rules::valid_hand_bits(state.hand.len());

    // HSM-17: 選牌兩段式狀態機 —— 已有選牌時必須以 PLAY / DISCARD / USE_CONSUMABLE 提交，不能再 SELECT。
    // 原本 SELECT 永遠合法，策略可無限 SELECT→SELECT 原地打轉直到 MAX_STEPS（確定性評估時 100% 卡死）。
    let selection_locked = valid_hand_mask != 0;
    data[0] = if in_blind && core_select { 1.0 } else { 0.0 }; // SELECT
    data[1] = if in_blind && core_play { 1.0 } else { 0.0 }; // PLAY
    data[2] = if in_blind && core_discard { 1.0 } else { 0.0 }; // DISCARD
    data[3] = if in_pre_blind { 1.0 } else { 0.0 }; // SELECT_BLIND
    data[4] = if in_post_blind { 1.0 } else { 0.0 }; // CASH_OUT

    let effective_joker_slots = state.effective_joker_slot_limit();
    let has_buyable_joker = in_shop
        && state.jokers.len() < effective_joker_slots
        && state.shop.items.iter().any(|item| state.can_afford(item.cost));
    data[5] = if has_buyable_joker { 1.0 } else { 0.0 }; // BUY_JOKER
    data[6] = if in_shop { 1.0 } else { 0.0 }; // NEXT_ROUND
    let can_reroll = in_shop && state.can_afford(state.current_reroll_cost());
    data[7] = if can_reroll { 1.0 } else { 0.0 }; // REROLL

    let has_sellable_joker = state.jokers.iter().any(|j| j.enabled && !j.is_eternal);
    // 遊戲在 Blind 中也能賣 Joker（Luchador / Verdant Leaf 靠這個停用 Boss）
    data[8] = if (in_shop || in_blind) && has_sellable_joker {
        1.0
    } else {
        0.0
    }; // SELL_JOKER
    data[9] = if can_skip { 1.0 } else { 0.0 }; // SKIP_BLIND

    let mut consumable_slot_mask = [false; CONSUMABLE_SLOT_COUNT];
    for i in 0..CONSUMABLE_SLOT_COUNT {
        if let Some(c) = state.consumables.items.get(i) {
            consumable_slot_mask[i] = if in_blind {
                consumable_usable_in_blind(c, state)
            } else if in_shop {
                consumable_usable_in_shop(c, state)
            } else {
                false
            };
        }
    }
    let any_usable_consumable = consumable_slot_mask.iter().any(|&u| u);
    data[10] = if any_usable_consumable { 1.0 } else { 0.0 }; // USE_CONSUMABLE

    let can_buy_voucher = in_shop
        && state
            .shop_voucher
            .as_ref()
            .map(|v| state.can_afford(state.voucher_effects.apply_discount(v.cost())))
            .unwrap_or(false);
    data[11] = if can_buy_voucher { 1.0 } else { 0.0 }; // BUY_VOUCHER

    let has_buyable_pack = in_shop
        && state.shop_packs.iter().any(|p| state.can_afford(p.cost));
    data[12] = if has_buyable_pack { 1.0 } else { 0.0 }; // BUY_PACK
    offset += ACTION_TYPE_COUNT as usize;

    // Card selection (8 * 2 = 16)
    let can_select = in_blind && !state.hand.is_empty() && !selection_locked;
    for i in 0..HAND_SIZE {
        data[offset] = 1.0; // 不選（永遠合法：非選牌步時此動作頭為確定值，不貢獻梯度雜訊）
        data[offset + 1] = if can_select && i < state.hand.len() { 1.0 } else { 0.0 }; // 選（僅對實際存在的手牌索引開放）
        offset += 2;
    }

    // Blind selection (3): 嚴格對應 upcoming_blind (Small / Big / Boss)
    data[offset] = if in_pre_blind && upcoming_blind == BlindType::Small { 1.0 } else { 0.0 };
    data[offset + 1] = if in_pre_blind && upcoming_blind == BlindType::Big { 1.0 } else { 0.0 };
    data[offset + 2] = if in_pre_blind && upcoming_blind == BlindType::Boss { 1.0 } else { 0.0 };
    offset += 3;

    // Shop joker purchase (2)
    for i in 0..SHOP_JOKER_COUNT {
        let can_buy = in_shop
            && state
                .shop
                .items
                .get(i)
                .map(|item| state.can_afford(item.cost))
                .unwrap_or(false)
            && state.jokers.len() < effective_joker_slots;
        data[offset + i] = if can_buy { 1.0 } else { 0.0 };
    }
    offset += SHOP_JOKER_COUNT;

    // Sell joker slots (5)
    for i in 0..JOKER_SLOTS {
        let can_sell = (in_shop || in_blind)
            && i < state.jokers.len()
            && state.jokers[i].enabled
            && !state.jokers[i].is_eternal;
        data[offset + i] = if can_sell { 1.0 } else { 0.0 };
    }
    offset += JOKER_SLOTS;

    // Reroll (1)
    data[offset] = if can_reroll { 1.0 } else { 0.0 };
    offset += 1;

    // Skip Blind (1)
    data[offset] = if can_skip { 1.0 } else { 0.0 };
    offset += 1;

    // Use consumable (2) — 與 data[10] 及 Amber 阻擋完全同步
    for i in 0..CONSUMABLE_SLOT_COUNT {
        data[offset + i] = if consumable_slot_mask[i] { 1.0 } else { 0.0 };
    }
    offset += CONSUMABLE_SLOT_COUNT;

    // Buy voucher (1)
    data[offset] = if can_buy_voucher { 1.0 } else { 0.0 };
    offset += SHOP_VOUCHER_COUNT;

    // Buy pack (2)
    for i in 0..SHOP_PACK_COUNT {
        let can_buy = in_shop
            && state
                .shop_packs
                .get(i)
                .map(|p| state.can_afford(p.cost))
                .unwrap_or(false);
        data[offset + i] = if can_buy { 1.0 } else { 0.0 };
    }

    Tensor {
        data,
        shape: vec![ACTION_MASK_SIZE],
    }
}

// ============================================================================
// 單元測試
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{BossBlind, Consumable, JokerId, JokerSlot, Stage, TarotId};
    use crate::service::state::{BoosterPack, BoosterPackType, EnvState};

    fn mask_data(state: &EnvState, done: bool) -> Vec<f32> {
        action_mask_from_state(state, done).data
    }

    #[test]
    fn test_action_mask_done_is_zeroed() {
        let state = EnvState::new(1);
        let data = mask_data(&state, true);
        assert_eq!(data.len(), ACTION_MASK_SIZE as usize);
        assert!(data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_action_mask_pre_blind() {
        let mut state = EnvState::new(1);
        state.stage = Stage::PreBlind;
        state.blind_type = None;

        let data = mask_data(&state, false);
        // Action types
        assert_eq!(data[3], 1.0); // SELECT_BLIND
        assert_eq!(data[9], 1.0); // SKIP_BLIND

        // Card selection: only "不選" is legal out of blind
        let selection_start = ACTION_TYPE_COUNT as usize;
        assert_eq!(data[selection_start], 1.0);
        assert_eq!(data[selection_start + 1], 0.0);

        // Blind selection: only Small is available initially
        let blind_start = selection_start + HAND_SIZE * 2;
        assert_eq!(data[blind_start], 1.0);
        assert_eq!(data[blind_start + 1], 0.0);
        assert_eq!(data[blind_start + 2], 0.0);
    }

    #[test]
    fn test_action_mask_blind_with_consumables_under_amber() {
        let mut state = EnvState::new(1);
        state.stage = Stage::Blind;
        state.deal();
        state.blind_type = Some(crate::game::BlindType::Boss);
        state.boss_blind = Some(BossBlind::Amber);
        state.consumables.items.clear();
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));

        let data = mask_data(&state, false);
        assert_eq!(data[0], 1.0); // SELECT
        // PLAY 和 DISCARD 需要 selected_mask > 0
        assert_eq!(data[1], 0.0); // PLAY（無已選牌）
        assert_eq!(data[2], 0.0); // DISCARD（無已選牌）
        assert_eq!(data[10], 0.0); // The Fool 沒有上一張可複製的消耗品
        // 遊戲的 Amber Acorn 只翻面 Joker，不擋消耗品（舊版自創的限制已移除）
        let mut s2 = state.clone();
        s2.consumables.items.clear();
        s2.consumables.add(Consumable::Planet(crate::game::PlanetId::Mercury));
        assert_eq!(mask_data(&s2, false)[10], 1.0);

        // 選中牌後 PLAY/DISCARD 應該開啟，SELECT 鎖定（HSM-17）
        state.selected_mask = 0b00001; // 選了第一張牌
        let data2 = mask_data(&state, false);
        assert_eq!(data2[0], 0.0); // SELECT（已選牌 → 必須提交）
        assert_eq!(data2[1], 1.0); // PLAY（有已選牌）
        assert_eq!(data2[2], 1.0); // DISCARD（有已選牌）
    }

    #[test]
    fn test_action_mask_shop_purchase_and_sell() {
        let mut state = EnvState::new(1);
        state.stage = Stage::Shop;
        state.money = 10;
        state.shop.items.push(crate::game::shop::ShopItem::new(JokerId::Joker, 6));
        state.shop_packs.push(BoosterPack {
            pack_type: BoosterPackType::Arcana,
            cost: 4,
        });
        state.shop_voucher = Some(crate::game::VoucherId::Grabber);
        state.jokers.push(JokerSlot::new(JokerId::Joker));

        let data = mask_data(&state, false);
        // Action types
        assert_eq!(data[5], 1.0); // BUY_JOKER
        assert_eq!(data[6], 1.0); // NEXT_ROUND
        assert_eq!(data[7], 1.0); // REROLL
        assert_eq!(data[11], 1.0); // BUY_VOUCHER
        assert_eq!(data[12], 1.0); // BUY_PACK

        // Buy Joker slot 0 should be available
        let shop_start = ACTION_TYPE_COUNT as usize + HAND_SIZE * 2 + 3;
        assert_eq!(data[shop_start], 1.0);

        // Sell joker slot 0 available (not eternal)
        let sell_start = shop_start + SHOP_JOKER_COUNT;
        assert_eq!(data[sell_start], 1.0);

        // Buy pack slot 0 available
        let pack_start = sell_start + JOKER_SLOTS + 1 + 1 + CONSUMABLE_SLOT_COUNT + SHOP_VOUCHER_COUNT;
        assert_eq!(data[pack_start], 1.0);
    }
}
