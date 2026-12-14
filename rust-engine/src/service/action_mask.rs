//! Action Mask 構建

use crate::proto::Tensor;

use super::state::EnvState;
use crate::game::{
    BlindType, BossBlind, Consumable, Edition, SpectralId, Stage, TarotId, ACTION_MASK_SIZE,
    ACTION_TYPE_COUNT, CONSUMABLE_SLOT_COUNT, HAND_SIZE, JOKER_SLOTS, PACK_SLOTS, SHOP_JOKER_COUNT,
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
    let auto = state.smart_consumable_target && n == 0;
    let pick = |max: usize| in_hand && ((n >= 1 && n <= max) || (auto && !state.hand.is_empty()));
    let whole_hand = in_hand && state.hand.len() > 1;
    match c {
        Consumable::Planet(_) => true,
        Consumable::Tarot(t) => match t {
            TarotId::TheHermit | TarotId::Temperance | TarotId::TheHighPriestess | TarotId::TheEmperor => true,
            TarotId::TheFool => matches!(state.last_used_consumable, Some(c) if c != Consumable::Tarot(TarotId::TheFool)),
            TarotId::Judgement => joker_room,
            TarotId::TheWheelOfFortune => editionless,
            TarotId::Death => in_hand && (n == 2 || (auto && state.hand.len() >= 2)),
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
            SpectralId::Aura => {
                in_hand
                    && ((n == 1 && state.hand[selected[0]].edition == Edition::Base)
                        || (auto && state.hand.iter().any(|c| c.edition == Edition::Base)))
            }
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

/// 每個參數區段在 mask 裡的起點（測試與工具用；版面見 action_mask_from_state）
#[derive(Clone, Copy, Debug)]
pub struct MaskOffsets {
    pub select: usize,
    pub blind: usize,
    pub buy: usize,
    pub sell: usize,
    pub reroll: usize,
    pub skip: usize,
    pub use_c: usize,
    pub voucher: usize,
    pub pack: usize,
    pub pick: usize,
    pub sell_c: usize,
}

pub const fn mask_offsets() -> MaskOffsets {
    let select = ACTION_TYPE_COUNT as usize;
    let blind = select + HAND_SIZE * 2;
    let buy = blind + 3;
    let sell = buy + SHOP_JOKER_COUNT;
    let reroll = sell + JOKER_SLOTS;
    let skip = reroll + 1;
    let use_c = skip + 1;
    let voucher = use_c + CONSUMABLE_SLOT_COUNT;
    let pack = voucher + SHOP_VOUCHER_COUNT;
    let pick = pack + SHOP_PACK_COUNT;
    let sell_c = pick + PACK_SLOTS;
    MaskOffsets { select, blind, buy, sell, reroll, skip, use_c, voucher, pack, pick, sell_c }
}

/// 從遊戲狀態構建 action mask tensor（0.3 版的版面，見 constants.rs 的 ACTION_MASK_SIZE）
pub fn action_mask_from_state(state: &EnvState, done: bool) -> Tensor {
    let mut data = vec![0.0; ACTION_MASK_SIZE as usize];
    if done {
        return Tensor { data, shape: vec![ACTION_MASK_SIZE] };
    }

    let in_pack = state.open_pack.is_some();
    // 卡包只在商店與選 Blind 的畫面打開，Blind 裡不會有卡包
    let in_blind = state.stage == Stage::Blind;
    let in_pre_blind = !in_pack && state.stage == Stage::PreBlind;
    let in_post_blind = !in_pack && state.stage == Stage::PostBlind;
    let in_shop = !in_pack && state.stage == Stage::Shop;
    let alive = in_pack || in_blind || in_pre_blind || in_post_blind || in_shop;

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
    // 卡包裡（Arcana / Spectral 的手牌）也能選牌給 Tarot 用；沒有出牌 / 棄牌可以清掉選牌，所以隨時能重選
    let pack_select = in_pack && !state.hand.is_empty();
    let can_select = (in_blind && core_select) || pack_select;

    let can_buy_item = |item: &crate::game::shop::ShopItem| {
        state.can_afford(item.cost) && super::step::shop_item_has_room(state, item)
    };
    let sellable = |i: usize| alive && i < state.jokers.len() && state.jokers[i].enabled && !state.jokers[i].is_eternal;
    // 有手牌（Blind 中，或 Arcana / Spectral 卡包發的手牌）時，要手牌的消耗品才可能能用
    let in_hand_now = !state.hand.is_empty();
    let usable = |i: usize| {
        alive
            && state
                .consumables
                .items()
                .get(i)
                .map(|c| consumable_usable(c, state, in_hand_now))
                .unwrap_or(false)
    };
    let voucher_ok = |i: usize| {
        in_shop
            && state
                .shop_vouchers
                .get(i)
                .map(|v| {
                    // 升級版要先買過前置（遊戲：Voucher Tag 不會在前置還沒買時給升級版）
                    v.prerequisite().map_or(true, |p| state.voucher_effects.has(p))
                        && !state.voucher_effects.has(*v)
                        && state.can_afford(state.voucher_effects.apply_discount(v.cost()))
                })
                .unwrap_or(false)
    };
    let pack_ok = |i: usize| in_shop && state.shop_packs.get(i).map(|p| state.can_afford(p.cost)).unwrap_or(false);
    let pick_ok = |i: usize| in_pack && super::step::pack_card_pickable(state, i);
    let sell_c_ok = |i: usize| alive && i < state.consumables.items().len();

    // ---- action types ----
    data[0] = if can_select { 1.0 } else { 0.0 }; // SELECT
    data[1] = if in_blind && core_play { 1.0 } else { 0.0 }; // PLAY
    data[2] = if in_blind && core_discard { 1.0 } else { 0.0 }; // DISCARD
    data[3] = if in_pre_blind { 1.0 } else { 0.0 }; // SELECT_BLIND
    data[4] = if in_post_blind { 1.0 } else { 0.0 }; // CASH_OUT
    data[5] = if in_shop && state.shop.items.iter().any(|it| can_buy_item(it)) { 1.0 } else { 0.0 }; // BUY（商店卡片）
    data[6] = if in_shop { 1.0 } else { 0.0 }; // NEXT_ROUND
    let can_reroll = in_shop && state.can_afford(state.current_reroll_cost());
    data[7] = if can_reroll { 1.0 } else { 0.0 }; // REROLL
    data[8] = if (0..JOKER_SLOTS).any(sellable) { 1.0 } else { 0.0 }; // SELL_JOKER（任何時候都能賣）
    data[9] = if can_skip { 1.0 } else { 0.0 }; // SKIP_BLIND
    data[10] = if (0..CONSUMABLE_SLOT_COUNT).any(usable) { 1.0 } else { 0.0 }; // USE_CONSUMABLE
    data[11] = if (0..SHOP_VOUCHER_COUNT).any(voucher_ok) { 1.0 } else { 0.0 }; // BUY_VOUCHER
    data[12] = if (0..SHOP_PACK_COUNT).any(pack_ok) { 1.0 } else { 0.0 }; // BUY_PACK
    data[13] = if (0..PACK_SLOTS).any(pick_ok) { 1.0 } else { 0.0 }; // PICK_PACK_CARD
    data[14] = if in_pack { 1.0 } else { 0.0 }; // SKIP_PACK
    data[15] = if !in_pack && super::step::can_reroll_boss(state) { 1.0 } else { 0.0 }; // REROLL_BOSS
    data[16] = if (0..CONSUMABLE_SLOT_COUNT).any(sell_c_ok) { 1.0 } else { 0.0 }; // SELL_CONSUMABLE
    data[17] = if in_blind && state.plays_left > 0 && !state.hand.is_empty() { 1.0 } else { 0.0 }; // PLAY_BEST（0.6+；手牌非空必有合法出牌，省去每步重算）
    data[18] = if in_blind && state.discards_left > 0 && !state.hand.is_empty() { 1.0 } else { 0.0 }; // DISCARD_BEST（0.8）
    let mut offset = ACTION_TYPE_COUNT as usize;

    // ---- 選牌（HAND_SIZE × 2）----
    for i in 0..HAND_SIZE {
        data[offset] = 1.0; // 不選（永遠合法：非選牌步時此動作頭為確定值，不貢獻梯度雜訊）
        data[offset + 1] = if can_select && i < state.hand.len() { 1.0 } else { 0.0 };
        offset += 2;
    }

    // ---- 選 Blind（3）：嚴格對應 upcoming_blind ----
    data[offset] = if in_pre_blind && upcoming_blind == BlindType::Small { 1.0 } else { 0.0 };
    data[offset + 1] = if in_pre_blind && upcoming_blind == BlindType::Big { 1.0 } else { 0.0 };
    data[offset + 2] = if in_pre_blind && upcoming_blind == BlindType::Boss { 1.0 } else { 0.0 };
    offset += 3;

    let put = |n: usize, ok: &dyn Fn(usize) -> bool, data: &mut Vec<f32>, offset: &mut usize| {
        for i in 0..n {
            data[*offset + i] = if ok(i) { 1.0 } else { 0.0 };
        }
        *offset += n;
    };
    put(SHOP_JOKER_COUNT, &|i| in_shop && state.shop.items.get(i).map(|it| can_buy_item(it)).unwrap_or(false), &mut data, &mut offset);
    put(JOKER_SLOTS, &sellable, &mut data, &mut offset);
    put(1, &|_| can_reroll, &mut data, &mut offset); // 參數頭與類型同一個條件
    put(1, &|_| can_skip, &mut data, &mut offset);
    put(CONSUMABLE_SLOT_COUNT, &usable, &mut data, &mut offset);
    put(SHOP_VOUCHER_COUNT, &voucher_ok, &mut data, &mut offset);
    put(SHOP_PACK_COUNT, &pack_ok, &mut data, &mut offset);
    put(PACK_SLOTS, &pick_ok, &mut data, &mut offset);
    put(CONSUMABLE_SLOT_COUNT, &sell_c_ok, &mut data, &mut offset);
    debug_assert_eq!(offset, ACTION_MASK_SIZE as usize);

    Tensor { data, shape: vec![ACTION_MASK_SIZE] }
}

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
        state.consumables.clear();
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));

        let data = mask_data(&state, false);
        assert_eq!(data[0], 1.0); // SELECT
        // PLAY 和 DISCARD 需要 selected_mask > 0
        assert_eq!(data[1], 0.0); // PLAY（無已選牌）
        assert_eq!(data[2], 0.0); // DISCARD（無已選牌）
        assert_eq!(data[10], 0.0); // The Fool 沒有上一張可複製的消耗品
        // 遊戲的 Amber Acorn 只翻面 Joker，不擋消耗品（舊版自創的限制已移除）
        let mut s2 = state.clone();
        s2.consumables.clear();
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
            pack_size: crate::service::state::PackSize::Normal,
            couponed: false,
            pack_type: BoosterPackType::Arcana,
            cost: 4,
        });
        state.shop_vouchers = vec![crate::game::VoucherId::Grabber];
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
