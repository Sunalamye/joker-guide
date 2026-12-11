//! Action Mask 構建

use crate::proto::Tensor;

use super::state::EnvState;
use crate::game::{
    BlindType, BossBlind, Consumable, Edition, SpectralId, Stage, TarotId, ACTION_MASK_SIZE,
    ACTION_TYPE_COUNT, CONSUMABLE_SLOT_COUNT, HAND_SIZE, JOKER_SLOTS, SHOP_JOKER_COUNT,
    SHOP_PACK_COUNT, SHOP_VOUCHER_COUNT,
};

/// 消耗品能不能用（遊戲 can_use_consumeable）。`in_hand`：正在選手牌（Blind 中）。
///
/// 不需要手牌的：Hermit、Temperance、Planet、Black Hole 隨時可用；Emperor / High Priestess 用掉自己就有空位；
/// The Fool 要有上一張 Tarot/Planet 且不是 The Fool；Judgement / Wraith / The Soul 要有 Joker 空位；
/// Wheel of Fortune、Ectoplasm、Hex 要有沒版本的 Joker；Ankh 要有 Joker、Joker 上限 > 1 且還有空位。
/// 需要手牌的（只在選手牌時）：選 1..=上限張（Death 剛好 2 張；Aura 1 張且沒版本）；
/// Familiar、Grim、Incantation、Immolate、Sigil、Ouija 手上要多於 1 張。
pub fn consumable_usable(c: &Consumable, state: &EnvState, in_hand: bool) -> bool {
    let selected: Vec<usize> = (0..state.hand.len())
        .filter(|&i| ((state.selected_mask >> i) & 1) == 1)
        .collect();
    let n = selected.len();
    let joker_room = state.jokers.len() < state.effective_joker_slot_limit();
    // Negative 也是版本（引擎另存在 is_negative）
    let editionless = state.jokers.iter().any(|j| j.enabled && j.edition == Edition::Base && !j.is_negative);
    let pick = |max: usize| in_hand && n >= 1 && n <= max;
    let whole_hand = in_hand && state.hand.len() > 1;
    match c {
        Consumable::Planet(_) => true,
        Consumable::Tarot(t) => match t {
            TarotId::TheHermit | TarotId::Temperance | TarotId::TheHighPriestess | TarotId::TheEmperor => true,
            TarotId::TheFool => matches!(state.last_used_consumable, Some(c) if c != Consumable::Tarot(TarotId::TheFool)),
            TarotId::Judgement => joker_room,
            TarotId::TheWheelOfFortune => editionless,
            TarotId::Death => in_hand && n == 2,
            TarotId::TheMagician | TarotId::TheEmpress | TarotId::TheHierophant | TarotId::Strength
            | TarotId::TheHangedMan => pick(2),
            TarotId::TheStar | TarotId::TheMoon | TarotId::TheSun | TarotId::TheWorld => pick(3),
            TarotId::TheLovers | TarotId::TheChariot | TarotId::Justice | TarotId::TheDevil | TarotId::TheTower => {
                pick(1)
            }
        },
        Consumable::Spectral(s) => match s {
            SpectralId::BlackHole => true,
            SpectralId::Wraith | SpectralId::TheSoul => joker_room,
            SpectralId::Ectoplasm | SpectralId::Hex => editionless,
            SpectralId::Ankh => !state.jokers.is_empty() && state.effective_joker_slot_limit() > 1 && joker_room,
            SpectralId::Aura => in_hand && n == 1 && state.hand[selected[0]].edition == Edition::Base,
            SpectralId::Talisman | SpectralId::DejaVu | SpectralId::Trance | SpectralId::Medium | SpectralId::Cryptid => {
                pick(1)
            }
            SpectralId::Familiar
            | SpectralId::Grim
            | SpectralId::Incantation
            | SpectralId::Immolate
            | SpectralId::Sigil
            | SpectralId::Ouija => whole_hand,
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
    // 遊戲：Negative Joker 自帶一格，Joker 滿了也能買（但不超過觀測的格數）
    let can_buy_item = |item: &crate::game::shop::ShopItem| {
        state.can_afford(item.cost)
            && state.jokers.len() < (effective_joker_slots + usize::from(item.joker.is_negative)).min(JOKER_SLOTS)
    };
    let has_buyable_joker = in_shop && state.shop.items.iter().any(|item| can_buy_item(item));
    data[5] = if has_buyable_joker { 1.0 } else { 0.0 }; // BUY_JOKER
    data[6] = if in_shop { 1.0 } else { 0.0 }; // NEXT_ROUND
    let can_reroll = in_shop && state.can_afford(state.current_reroll_cost());
    data[7] = if can_reroll { 1.0 } else { 0.0 }; // REROLL

    let has_sellable_joker = state.jokers.iter().any(|j| j.enabled && !j.is_eternal);
    // 遊戲在 Blind 中也能賣 Joker（Luchador / Verdant Leaf 靠這個停用 Boss）
    // 遊戲在選 Blind、結算畫面也能賣 Joker、用不需要手牌的消耗品
    data[8] = if (in_shop || in_blind || in_pre_blind || in_post_blind) && has_sellable_joker {
        1.0
    } else {
        0.0
    }; // SELL_JOKER
    data[9] = if can_skip { 1.0 } else { 0.0 }; // SKIP_BLIND

    let mut consumable_slot_mask = [false; CONSUMABLE_SLOT_COUNT];
    for i in 0..CONSUMABLE_SLOT_COUNT {
        if let Some(c) = state.consumables.items.get(i) {
            consumable_slot_mask[i] =
                (in_blind || in_shop || in_pre_blind || in_post_blind) && consumable_usable(c, state, in_blind);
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
        let can_buy = in_shop && state.shop.items.get(i).map(|item| can_buy_item(item)).unwrap_or(false);
        data[offset + i] = if can_buy { 1.0 } else { 0.0 };
    }
    offset += SHOP_JOKER_COUNT;

    // Sell joker slots (5)
    for i in 0..JOKER_SLOTS {
        let can_sell = (in_shop || in_blind || in_pre_blind || in_post_blind)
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
            couponed: false,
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
