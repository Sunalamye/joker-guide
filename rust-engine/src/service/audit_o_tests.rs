//! 稽核 O：0.3 的動作與觀測（卡包階段、賣消耗品、重抽 Boss、商店的卡片格、觀測版面）。
//! 來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::obs_schema::{full_offset, FULL_SIZE, SCHEMA};
use crate::game::shop::ShopCard;
use crate::game::{
    Consumable, DeckType, JokerId, JokerSlot, SpectralId, Stage, Stake, TagId, TarotId, VoucherId,
    ACTION_MASK_SIZE, ACTION_TYPE_BUY_PACK, ACTION_TYPE_COUNT, ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PICK_PACK_CARD, ACTION_TYPE_REROLL, ACTION_TYPE_REROLL_BOSS, ACTION_TYPE_SELECT,
    ACTION_TYPE_SELL_CONSUMABLE, ACTION_TYPE_SKIP_PACK, OBS_SIZE,
};
use crate::service::action_mask::mask_offsets;
use crate::service::observation::{compress_observation, decompress_observation, COMPACT_OBS_SIZE};
use crate::service::state::{BoosterPack, BoosterPackType, PackCard, PackSize};
use crate::service::step::{open_pack, pack_card_pickable};
use crate::service::{action_mask_from_state, execute_step_logic, observation_from_state, EnvState};

fn shop(seed: u64) -> EnvState {
    let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::White);
    while !s.consumables.items().is_empty() {
        s.consumables.use_item(0);
    }
    s.stage = Stage::Shop;
    s.money = 100;
    s
}

fn mask(s: &EnvState) -> Vec<f32> {
    action_mask_from_state(s, false).data
}

#[test]
fn o_buying_a_pack_opens_it_and_only_pack_actions_are_legal() {
    let mut s = shop(1);
    s.shop_packs = vec![BoosterPack::new(BoosterPackType::Buffoon, PackSize::Normal)];
    let money = s.money;
    execute_step_logic(&mut s, ACTION_TYPE_BUY_PACK, 0, &[]);
    assert_eq!(s.money, money - 4);
    let p = s.open_pack.as_ref().expect("pack opens");
    assert_eq!((p.cards.len(), p.choose_left), (2, 1));
    let m = mask(&s);
    let o = mask_offsets();
    assert_eq!(m[ACTION_TYPE_PICK_PACK_CARD as usize], 1.0);
    assert_eq!(m[ACTION_TYPE_SKIP_PACK as usize], 1.0);
    assert_eq!(m[ACTION_TYPE_NEXT_ROUND as usize], 0.0);
    assert_eq!(m[ACTION_TYPE_REROLL as usize], 0.0);
    assert_eq!(&m[o.pick..o.pick + 2], &[1.0, 1.0]);
    assert!(m[o.pick + 2..o.sell_c].iter().all(|&x| x == 0.0));
    // 下一步只能拿或跳過：NEXT_ROUND 在卡包打開時不做事
    execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert_eq!(s.stage, Stage::Shop);
    assert!(s.open_pack.is_some());
    execute_step_logic(&mut s, ACTION_TYPE_PICK_PACK_CARD, 1, &[]);
    assert!(s.open_pack.is_none());
    assert_eq!(s.jokers.len(), 1);
}

#[test]
fn o_skipping_a_pack_feeds_red_card() {
    let mut s = shop(2);
    s.jokers = vec![JokerSlot::new(JokerId::RedCard)];
    open_pack(&mut s, BoosterPackType::Standard, PackSize::Jumbo);
    assert_eq!(s.open_pack.as_ref().unwrap().cards.len(), 5);
    let deck = s.deck.len();
    execute_step_logic(&mut s, ACTION_TYPE_SKIP_PACK, 0, &[]);
    assert!(s.open_pack.is_none());
    assert_eq!(s.deck.len(), deck);
    assert_eq!(s.jokers[0].ab.mult, 3.0);
}

#[test]
fn o_arcana_pack_deals_a_hand_and_tarots_act_on_it() {
    let mut s = shop(3);
    open_pack(&mut s, BoosterPackType::Arcana, PackSize::Normal);
    assert_eq!(s.hand.len(), s.effective_hand_size());
    // 把卡包內容換成 Strength：要先選 1–2 張手牌才拿得到
    s.open_pack.as_mut().unwrap().cards = vec![
        PackCard::Consumable(Consumable::Tarot(TarotId::Strength)),
        PackCard::Consumable(Consumable::Tarot(TarotId::TheHermit)),
    ];
    assert!(!pack_card_pickable(&s, 0));
    assert!(pack_card_pickable(&s, 1));
    let rank = s.hand[0].rank;
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    assert!(pack_card_pickable(&s, 0));
    execute_step_logic(&mut s, ACTION_TYPE_PICK_PACK_CARD, 0, &[]);
    // 當場使用，不佔消耗品格；卡包關掉後手牌回到牌組
    assert!(s.consumables.items().is_empty());
    assert!(s.open_pack.is_none() && s.hand.is_empty());
    let want = if rank == 14 { 2 } else { rank + 1 };
    let n = s.deck.iter().filter(|c| c.rank == want).count();
    assert!(n >= 5, "rank {rank} → {want}: {n} cards");
}

#[test]
fn o_selling_consumables_anytime() {
    let mut s = shop(4);
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add(Consumable::Spectral(SpectralId::Hex));
    s.stage = Stage::PreBlind;
    let o = mask_offsets();
    let m = mask(&s);
    assert_eq!(m[ACTION_TYPE_SELL_CONSUMABLE as usize], 1.0);
    assert_eq!(&m[o.sell_c..o.sell_c + 3], &[1.0, 1.0, 0.0]);
    let money = s.money;
    execute_step_logic(&mut s, ACTION_TYPE_SELL_CONSUMABLE, 1, &[]); // Spectral $4 → 賣 $2
    assert_eq!(s.money, money + 2);
    execute_step_logic(&mut s, ACTION_TYPE_SELL_CONSUMABLE, 0, &[]); // Tarot $3 → 賣 $1
    assert_eq!(s.money, money + 3);
    assert!(s.consumables.items().is_empty());
    // Gift Card 的加價與 Negative 的 +$5
    let mut s = shop(5);
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add_negative(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add_extra_value_all(2);
    assert_eq!(s.consumable_sell_value(0), 3);
    assert_eq!(s.consumable_sell_value(1), 6); // Negative: floor((3+5)/2) + 2
}

#[test]
fn o_perkeo_copy_is_negative_and_takes_no_slot() {
    let mut s = shop(6);
    s.jokers = vec![JokerSlot::new(JokerId::Perkeo)];
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    assert!(s.consumables.is_full());
    execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert_eq!(s.consumables.items().len(), 3);
    assert!(s.consumables.is_negative(2));
    assert_eq!(s.consumables.used(), 2);
    let obs = observation_from_state(&s).data;
    let (f, _) = full_offset("consumable2.flags").unwrap();
    assert_eq!(obs[f], 1.0);
}

#[test]
fn o_boss_reroll_needs_the_voucher_and_ten_dollars() {
    let mut s = shop(7);
    s.stage = Stage::PreBlind;
    s.roll_upcoming_boss();
    assert_eq!(mask(&s)[ACTION_TYPE_REROLL_BOSS as usize], 0.0);
    s.voucher_effects.grant(VoucherId::DirectorsCut);
    assert_eq!(mask(&s)[ACTION_TYPE_REROLL_BOSS as usize], 1.0);
    execute_step_logic(&mut s, ACTION_TYPE_REROLL_BOSS, 0, &[]);
    assert_eq!(s.money, 90);
    // Director's Cut：每個 Ante 一次
    assert_eq!(mask(&s)[ACTION_TYPE_REROLL_BOSS as usize], 0.0);
    execute_step_logic(&mut s, ACTION_TYPE_REROLL_BOSS, 0, &[]);
    assert_eq!(s.money, 90);
    // Retcon：不限次數
    s.voucher_effects.grant(VoucherId::Retcon);
    for _ in 0..3 {
        execute_step_logic(&mut s, ACTION_TYPE_REROLL_BOSS, 0, &[]);
    }
    assert_eq!(s.money, 60);
    s.money = 9;
    assert_eq!(mask(&s)[ACTION_TYPE_REROLL_BOSS as usize], 0.0);
}

#[test]
fn o_shop_has_two_card_slots_plus_overstock_and_typed_cards() {
    let mut s = shop(8);
    s.refresh_shop();
    assert_eq!(s.shop.items.len(), 2);
    s.voucher_effects.grant(VoucherId::Overstock);
    s.refresh_shop();
    assert_eq!(s.shop.items.len(), 3);
    s.voucher_effects.grant(VoucherId::OverstockPlus);
    s.refresh_shop();
    assert_eq!(s.shop.items.len(), 4);
    // 權重 Joker 20 / Tarot 4 / Planet 4：約 71% Joker
    let (mut jokers, mut cards, mut playing, mut spectral) = (0, 0, 0, 0);
    for _ in 0..500 {
        s.refresh_shop();
        for it in &s.shop.items {
            match &it.other {
                None => jokers += 1,
                Some(ShopCard::Consumable(Consumable::Spectral(_))) => spectral += 1,
                Some(ShopCard::Consumable(_)) => cards += 1,
                Some(ShopCard::Playing(_)) => playing += 1,
            }
        }
    }
    let frac = jokers as f64 / (jokers + cards) as f64;
    assert!((frac - 20.0 / 28.0).abs() < 0.03, "{frac}");
    assert_eq!((playing, spectral), (0, 0));
    // Magic Trick：撲克牌也會出現；Ghost Deck：Spectral 也會出現，且開局有 Hex
    let mut s = EnvState::new_with_config(9, DeckType::Ghost, Stake::White);
    assert_eq!(s.consumables.items(), vec![Consumable::Spectral(SpectralId::Hex)]);
    s.voucher_effects.grant(VoucherId::Magic_Trick);
    let (mut playing, mut spectral) = (0, 0);
    for _ in 0..300 {
        s.refresh_shop();
        for it in &s.shop.items {
            match &it.other {
                Some(ShopCard::Playing(_)) => playing += 1,
                Some(ShopCard::Consumable(Consumable::Spectral(_))) => spectral += 1,
                _ => {}
            }
        }
    }
    assert!(playing > 0 && spectral > 0, "{playing} {spectral}");
}

#[test]
fn o_buying_a_playing_card_adds_it_to_the_deck() {
    let mut s = shop(10);
    s.voucher_effects.grant(VoucherId::Magic_Trick);
    for _ in 0..200 {
        s.refresh_shop();
        if let Some(i) = s.shop.items.iter().position(|it| matches!(it.other, Some(ShopCard::Playing(_)))) {
            let n = s.deck.len();
            execute_step_logic(&mut s, crate::game::ACTION_TYPE_BUY_JOKER, i as u32, &[]);
            assert_eq!(s.deck.len(), n + 1);
            return;
        }
    }
    panic!("no playing card in 200 shops");
}

#[test]
fn o_offered_tags_are_observed() {
    let s = EnvState::new_with_config(11, DeckType::Red, Stake::White);
    let obs = observation_from_state(&s).data;
    for k in 0..2 {
        let (o, w) = full_offset(&format!("offered_tag{k}")).unwrap();
        let t: TagId = s.blind_tags[k].expect("tags rolled at the start of the ante");
        let hot: Vec<usize> = (0..w).filter(|&i| obs[o + i] == 1.0).collect();
        assert_eq!(hot, vec![t.to_index()]);
    }
}

#[test]
fn o_layout_sizes_and_compact_round_trip() {
    assert_eq!(SCHEMA.iter().map(|f| f.width).sum::<usize>(), FULL_SIZE);
    assert_eq!(OBS_SIZE as usize, FULL_SIZE);
    assert_eq!(ACTION_MASK_SIZE as usize, mask_offsets().sell_c + crate::game::CONSUMABLE_SLOT_COUNT);
    assert_eq!(ACTION_TYPE_COUNT, 17);
    let mut s = shop(12);
    s.jokers = vec![JokerSlot::new(JokerId::Perkeo), JokerSlot::new(JokerId::RedCard)];
    s.refresh_shop();
    open_pack(&mut s, BoosterPackType::Arcana, PackSize::Mega);
    let full = observation_from_state(&s).data;
    let mut compact = vec![0.0; COMPACT_OBS_SIZE];
    compress_observation(&full, &mut compact);
    assert_eq!(decompress_observation(&compact), full);
}

#[test]
fn o_merchant_vouchers_raise_tarot_and_planet_weights() {
    let mut s = shop(13);
    s.voucher_effects.grant(VoucherId::Tarot_Merchant);
    s.voucher_effects.grant(VoucherId::Planet_Merchant);
    let (mut jokers, mut cards) = (0, 0);
    for _ in 0..600 {
        s.refresh_shop();
        for it in &s.shop.items {
            if it.is_joker() { jokers += 1 } else { cards += 1 }
        }
    }
    // Joker 20、Tarot 9.6、Planet 9.6
    let frac = jokers as f64 / (jokers + cards) as f64;
    assert!((frac - 20.0 / 39.2).abs() < 0.03, "{frac}");
}

#[test]
fn o_observation_shows_debuffed_and_forced_cards() {
    let mut s = shop(14);
    s.stage = Stage::Blind;
    s.deck.append(&mut s.hand);
    s.draw_to_hand(8);
    s.hand[0].debuffed = true;
    s.hand[1].forced = true;
    let obs = observation_from_state(&s).data;
    let (c0, _) = full_offset("hand0.card").unwrap();
    let (c1, _) = full_offset("hand1.card").unwrap();
    assert_eq!((obs[c0 + 4], obs[c0 + 5]), (1.0, 0.0));
    assert_eq!((obs[c1 + 4], obs[c1 + 5]), (0.0, 1.0));
}

#[test]
fn o_pack_selection_can_be_changed() {
    // 只有 Death（剛好 2 張）時選了 4 張：要能重選，不是只能跳過
    let mut s = shop(15);
    open_pack(&mut s, BoosterPackType::Arcana, PackSize::Normal);
    s.open_pack.as_mut().unwrap().cards = vec![PackCard::Consumable(Consumable::Tarot(TarotId::Death))];
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1111, &[]);
    assert!(!pack_card_pickable(&s, 0));
    assert_eq!(mask(&s)[ACTION_TYPE_SELECT as usize], 1.0);
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b11, &[]);
    assert_eq!(s.selected_mask, 0b11);
    assert!(pack_card_pickable(&s, 0));
    execute_step_logic(&mut s, ACTION_TYPE_PICK_PACK_CARD, 0, &[]);
    assert!(s.open_pack.is_none());
}

#[test]
fn o_astronomer_from_a_pack_reprices_the_shop() {
    let mut s = shop(16);
    s.shop_packs = vec![
        BoosterPack::new(BoosterPackType::Buffoon, PackSize::Normal),
        BoosterPack::new(BoosterPackType::Celestial, PackSize::Normal),
    ];
    execute_step_logic(&mut s, ACTION_TYPE_BUY_PACK, 0, &[]);
    assert_eq!(s.shop_packs[0].cost, 4);
    s.open_pack.as_mut().unwrap().cards[0] = PackCard::Joker(JokerSlot::new(JokerId::Astronomer));
    execute_step_logic(&mut s, ACTION_TYPE_PICK_PACK_CARD, 0, &[]);
    assert!(s.jokers.iter().any(|j| j.id == JokerId::Astronomer));
    assert_eq!(s.shop_packs[0].cost, 0); // Celestial 卡包變免費
}

#[test]
fn o_voucher_tag_never_offers_an_upgrade_before_its_base_is_bought() {
    use crate::game::{Tag, VoucherId as V};
    for seed in 0..200 {
        let mut s = shop(seed);
        s.shop_vouchers = vec![V::Overstock];
        s.tags.push(Tag::new(TagId::VoucherTag));
        s.tags.push(Tag::new(TagId::VoucherTag));
        crate::service::tag_events::shop_opened(&mut s);
        for v in &s.shop_vouchers {
            if let Some(p) = v.prerequisite() {
                assert!(s.voucher_effects.has(p), "{v:?} offered before {p:?}");
            }
        }
        let mut uniq = s.shop_vouchers.clone();
        uniq.dedup();
        assert_eq!(uniq.len(), s.shop_vouchers.len());
    }
    // 遮罩：前置沒買的升級版不能買
    let mut s = shop(1);
    s.shop_vouchers = vec![V::Overstock, V::OverstockPlus];
    let off = mask_offsets().voucher;
    assert_eq!(&mask(&s)[off..off + 2], &[1.0, 0.0]);
}

#[test]
fn o_buying_a_consumable_is_reported_as_a_purchase() {
    let mut s = shop(17);
    for _ in 0..200 {
        s.refresh_shop();
        if let Some(i) = s.shop.items.iter().position(|it| matches!(it.other, Some(ShopCard::Consumable(_)))) {
            let r = execute_step_logic(&mut s, crate::game::ACTION_TYPE_BUY_JOKER, i as u32, &[]);
            let info = crate::service::info::step_env_info(&s, &r, crate::game::ACTION_TYPE_BUY_JOKER);
            assert_eq!(info.shop_item_bought, 2);
            return;
        }
    }
    panic!("no consumable in 200 shops");
}

#[test]
fn o_pack_emperor_needs_a_free_consumable_slot() {
    let mut s = shop(18);
    open_pack(&mut s, BoosterPackType::Arcana, PackSize::Normal);
    s.open_pack.as_mut().unwrap().cards = vec![
        PackCard::Consumable(Consumable::Tarot(TarotId::TheEmperor)),
        PackCard::Consumable(Consumable::Tarot(TarotId::TheHermit)),
    ];
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    assert!(s.consumables.is_full());
    assert!(!pack_card_pickable(&s, 0));
    assert!(pack_card_pickable(&s, 1));
    execute_step_logic(&mut s, ACTION_TYPE_SELL_CONSUMABLE, 0, &[]);
    assert!(pack_card_pickable(&s, 0));
    execute_step_logic(&mut s, ACTION_TYPE_PICK_PACK_CARD, 0, &[]);
    assert_eq!(s.consumables.items().len(), 2); // 1 張舊的 + Emperor 給的 1 張（只剩 1 格）
}

#[test]
fn o_shop_quality_counts_only_jokers() {
    let mut s = shop(19);
    s.refresh_shop();
    let q = crate::game::calculate_shop_quality(&s.shop, &s.jokers);
    let mut only_cards = s.shop.clone();
    only_cards.items.retain(|it| !it.is_joker());
    if !only_cards.items.is_empty() {
        assert_eq!(crate::game::calculate_shop_quality(&only_cards, &s.jokers), 0.0);
    }
    let mut only_jokers = s.shop.clone();
    only_jokers.items.retain(|it| it.is_joker());
    assert_eq!(crate::game::calculate_shop_quality(&only_jokers, &s.jokers), q);
}
