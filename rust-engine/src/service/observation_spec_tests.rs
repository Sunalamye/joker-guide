//! 觀測的每個欄位都照規格寫（異變測試發現舊測試只檢查了版面與少數欄位）。
//! 規格：每個標量的公式、牌 / Joker / 商店 / 消耗品 / Tag / 卡包的編碼，見 game::obs_schema 與 docs。

use crate::game::obs_schema::{full_offset, SCHEMA};
use crate::game::shop::{ShopCard, ShopItem};
use crate::game::{
    BlindType, BossBlind, Card, Consumable, DeckType, Edition, Enhancement, HandId, JokerId, JokerSlot, Seal,
    SpectralId, Stage, Stake, Tag, TagId, TarotId, VoucherId, BOSS_BLIND_COUNT, DISCARDS_PER_BLIND, MAX_STEPS,
    PLAYS_PER_BLIND, VOUCHER_FEATURES,
};
use crate::service::observation::{compress_observation, decompress_observation, COMPACT_OBS_SIZE};
use crate::service::state::{BoosterPack, BoosterPackType, PackSize};
use crate::service::{observation_from_state, EnvState};

fn field<'a>(obs: &'a [f32], name: &str) -> &'a [f32] {
    let (o, w) = full_offset(name).unwrap_or_else(|| panic!("no field {name}"));
    &obs[o..o + w]
}

/// id 欄位：one-hot 的位置（空 = None）
fn id(obs: &[f32], name: &str) -> Option<usize> {
    let f = field(obs, name);
    let hot: Vec<usize> = (0..f.len()).filter(|&i| f[i] == 1.0).collect();
    assert!(hot.len() <= 1 && f.iter().all(|&v| v == 0.0 || v == 1.0), "{name} is not one-hot: {f:?}");
    hot.first().copied()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

fn blind_state() -> EnvState {
    let mut s = EnvState::new_with_config(41, DeckType::Blue, Stake::Red);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Big);
    s.money = 37;
    s.reward = 6;
    s.plays_left = 3;
    s.discards_left = 1;
    s.round = 5;
    s.episode_step = 100;
    s.score = 150.0;
    s.hand_levels.upgrade(1);
    s.hand_levels.upgrade(1);
    s.tags = vec![Tag::new(TagId::DoubleTag), Tag::new(TagId::DoubleTag), Tag::new(TagId::CouponTag)];
    s.tags[2].used = true;
    s.voucher_effects.grant(VoucherId::Overstock);
    s.voucher_effects.grant(VoucherId::Grabber);
    s.deck.append(&mut s.hand);
    s.deck.append(&mut s.discarded);
    // 手牌：一對 K（選起來）+ 幾張有強化 / 封印 / 版本的牌
    let mut take = |rank: u8, suit: u8| {
        let i = s.deck.iter().position(|c| c.rank == rank && c.suit == suit).unwrap();
        s.deck.remove(i)
    };
    let mut hand = vec![take(13, 0), take(13, 1), take(2, 2), take(5, 3)];
    hand[2].enhancement = Enhancement::Glass;
    hand[2].seal = Seal::Red;
    hand[3].edition = Edition::Polychrome;
    s.hand = hand;
    s.selected_mask = 0b11;
    s.jokers = vec![JokerSlot::new(JokerId::Joker), JokerSlot::new(JokerId::GreedyJoker)];
    s.jokers[0].is_eternal = true;
    s.jokers[0].edition = Edition::Holographic;
    s.jokers[1].is_perishable = true;
    s.jokers[1].perishable_rounds = 3;
    s.jokers[1].is_rental = true;
    s.jokers[1].is_negative = true;
    s.jokers[1].debuffed = true;
    s.consumables.clear();
    s.consumables.add(Consumable::Tarot(TarotId::TheHermit));
    s.consumables.add_negative(Consumable::Spectral(SpectralId::Hex));
    s
}

#[test]
fn scalars_follow_their_formulas() {
    let s = blind_state();
    let obs = observation_from_state(&s).data;
    let sc = field(&obs, "scalars");
    let req = s.required_score() as f32;
    let want: Vec<(usize, f32)> = vec![
        (0, 150.0 / req),
        (1, 1.0 / 8.0),
        (2, 1.0 / 2.0), // Big = 1
        (3, 1.0 / 4.0), // Blind
        (4, 3.0 / PLAYS_PER_BLIND as f32),
        (5, 1.0 / DISCARDS_PER_BLIND as f32),
        (6, 0.37),
        (7, 6.0 / 20.0),
        (8, s.deck.len() as f32 / 52.0),
        (9, 2.0 / s.effective_joker_slot_limit() as f32),
        (10, 5.0 / 24.0),
        (11, 100.0 / MAX_STEPS as f32),
        (12, s.visible_boss().unwrap().to_int() as f32 / BOSS_BLIND_COUNT as f32),
        (13, 1.0 / s.consumables.capacity as f32), // Negative 不佔位
        (14, 2.0 / VOUCHER_FEATURES as f32),
        (15, 0.1),
        (16, 0.3), // 牌型 1 升兩級
        (28, 0.2), // 兩個沒用的 Tag
        (29, 0.0),
        (30, 0.0),
        (31, s.current_reroll_cost() as f32 / 20.0),
        (32, 0.0),
        (33, 0.0),
    ];
    for (k, v) in want {
        assert!(close(sc[k], v), "scalar {k}: {} vs {v}", sc[k]);
    }
    // 其他狀態：PreBlind、沒有 Blind、商店、無盡模式、能重抽 Boss
    let mut s = EnvState::new_with_config(42, DeckType::Red, Stake::White);
    s.money = 40;
    s.voucher_effects.grant(VoucherId::DirectorsCut);
    s.endless_mode = true;
    s.endless_ante = 3;
    let sc = observation_from_state(&s).data[..34].to_vec();
    assert!(close(sc[2], -0.5) && close(sc[3], 0.0) && close(sc[29], 1.0) && close(sc[30], 0.3) && close(sc[33], 1.0));
    s.stage = Stage::Shop;
    s.open_pack = None;
    crate::service::step::open_pack(&mut s, BoosterPackType::Buffoon, PackSize::Mega);
    let sc = observation_from_state(&s).data[..34].to_vec();
    assert!(close(sc[3], 0.75) && close(sc[32], 1.0) && close(sc[33], 0.0));
    s.stage = Stage::PostBlind;
    s.open_pack = None;
    assert!(close(observation_from_state(&s).data[3], 0.5));
    s.stage = Stage::End(crate::game::GameEnd::Lose);
    assert!(close(observation_from_state(&s).data[3], 1.0));
    // 沒有 Boss 可看時是 -0.1
    let mut s = EnvState::new(43);
    s.upcoming_boss = None;
    assert!(close(observation_from_state(&s).data[12], -0.1));
}

#[test]
fn hand_cards_selection_hand_type_and_deck() {
    let s = blind_state();
    let obs = observation_from_state(&s).data;
    assert_eq!(&field(&obs, "selection")[..5], &[1.0, 1.0, 0.0, 0.0, 0.0]);
    assert_eq!(id(&obs, "hand0.rank"), Some(12));
    assert_eq!(id(&obs, "hand1.suit"), Some(1));
    assert_eq!(id(&obs, "hand4.rank"), None);
    let c2 = field(&obs, "hand2.card");
    assert!(close(c2[0], Enhancement::Glass.to_int() as f32 / 8.0) && close(c2[1], Seal::Red.to_int() as f32 / 4.0));
    assert_eq!(c2[2], 0.0);
    let c3 = field(&obs, "hand3.card");
    assert!(close(c3[2], Edition::Polychrome.to_int() as f32 / 4.0) && c3[0] == 0.0 && c3[1] == 0.0);
    // 選的是一對 K
    assert_eq!(id(&obs, "hand_type"), Some(HandId::Pair.to_index()));
    // 牌組：每張 0.25；拿走的 K 是 0
    let deck = field(&obs, "deck");
    assert!(close(deck.iter().sum::<f32>(), s.deck.len() as f32 * 0.25));
    assert_eq!(deck[crate::game::card_index(s.hand[0])], 0.0);
    // Royal Flush 之後的牌型往前一格（觀測只有 12 種）
    let mut s = blind_state();
    let mut five = Vec::new();
    for _ in 0..5 {
        let mut c = Card::new(7, 2);
        c.enhancement = Enhancement::None;
        five.push(c);
    }
    s.hand = five;
    s.selected_mask = 0b11111;
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "hand_type"), Some(HandId::FlushFive.to_index() - 1));
    // 沒選牌：High Card
    s.selected_mask = 0;
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "hand_type"), Some(HandId::HighCard.to_index()));
}

#[test]
fn jokers_and_their_marks() {
    let s = blind_state();
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "joker0.id"), Some(JokerId::Joker.obs_index()));
    // [面朝下, debuff, Eternal, Perishable 剩餘/5, Rental, Negative, Foil, Holo, Poly]
    assert_eq!(field(&obs, "joker0.flags"), &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let f1 = field(&obs, "joker1.flags");
    assert_eq!((f1[1], f1[4], f1[5]), (1.0, 1.0, 1.0));
    assert!(close(f1[3], 0.6));
    assert_eq!(field(&obs, "joker2.flags"), &[0.0; 9]);
    assert_eq!(id(&obs, "joker2.id"), None);
}

#[test]
fn shop_vouchers_consumables_tags_and_ids() {
    let mut s = blind_state();
    s.stage = Stage::Shop;
    s.hand.clear();
    s.selected_mask = 0;
    let mut foil = ShopItem::new(JokerId::LustyJoker, 7);
    foil.joker.edition = Edition::Foil;
    foil.joker.is_eternal = true;
    let mut card = ShopItem::new(JokerId::Joker, 3);
    card.other = Some(ShopCard::Consumable(Consumable::Tarot(TarotId::Strength)));
    let mut playing = ShopItem::new(JokerId::Joker, 1);
    let mut pc = Card::new(9, 3);
    pc.seal = Seal::Gold;
    playing.other = Some(ShopCard::Playing(pc));
    s.shop.items = vec![foil, card, playing];
    s.shop_vouchers = vec![VoucherId::Hone];
    s.shop_packs = vec![BoosterPack::new(BoosterPackType::Arcana, PackSize::Jumbo)];
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "shop0.joker"), Some(JokerId::LustyJoker.obs_index()));
    assert_eq!(id(&obs, "shop0.consumable"), None);
    // [Foil, Holo, Poly, Negative, Eternal, Perishable, Rental, 價格/20]
    assert_eq!(&field(&obs, "shop0.flags")[..7], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    assert!(close(field(&obs, "shop0.flags")[7], 7.0 / 20.0));
    assert_eq!(id(&obs, "shop1.joker"), None);
    assert_eq!(id(&obs, "shop1.consumable"), Some(Consumable::Tarot(TarotId::Strength).to_global_index()));
    assert!(close(field(&obs, "shop1.flags")[7], 3.0 / 20.0));
    assert_eq!(id(&obs, "shop2.rank"), Some(8));
    assert!(close(field(&obs, "shop2.card")[1], Seal::Gold.to_int() as f32 / 4.0));
    assert_eq!(field(&obs, "shop3.flags"), &[0.0; 8]);
    assert_eq!(id(&obs, "deck_type"), Some(DeckType::Blue.to_index()));
    assert_eq!(id(&obs, "stake"), Some(Stake::Red.to_index()));
    assert_eq!(id(&obs, "boss"), Some(s.visible_boss().unwrap().to_int() as usize));
    let v = field(&obs, "vouchers");
    assert_eq!((v[VoucherId::Overstock.to_index()], v[VoucherId::Grabber.to_index()], v.iter().sum::<f32>()), (1.0, 1.0, 2.0));
    assert_eq!(id(&obs, "shop_voucher0.id"), Some(VoucherId::Hone.to_index()));
    assert!(close(field(&obs, "shop_voucher0.cost")[0], s.voucher_effects.apply_discount(VoucherId::Hone.cost()) as f32 / 20.0));
    assert_eq!(id(&obs, "shop_voucher1.id"), None);
    // 消耗品：[Negative, 售價/10]
    assert_eq!(id(&obs, "consumable0.id"), Some(Consumable::Tarot(TarotId::TheHermit).to_global_index()));
    let c0 = field(&obs, "consumable0.flags");
    assert!(c0[0] == 0.0 && close(c0[1], s.consumable_sell_value(0) as f32 / 10.0));
    assert_eq!(field(&obs, "consumable1.flags")[0], 1.0);
    assert_eq!(field(&obs, "consumable2.flags"), &[0.0, 0.0]);
    // Tag：每個沒用的 +0.2
    let t = field(&obs, "tags");
    assert!(close(t[TagId::DoubleTag.to_index()], 0.4) && t[TagId::CouponTag.to_index()] == 0.0);
    // 商店卡包：[種類 id, 大小 id, 價格/10]
    assert_eq!(id(&obs, "shop_pack0.kind"), Some(BoosterPackType::Arcana.to_index()));
    assert!(close(field(&obs, "shop_pack0.cost")[0], 0.6));
    assert_eq!(id(&obs, "shop_pack1.kind"), None);
    assert_eq!(id(&obs, "open_pack.kind"), None);
}

#[test]
fn tags_cap_and_offered_tags_follow_the_blind() {
    let mut s = EnvState::new(44);
    s.tags = (0..7).map(|_| Tag::new(TagId::DoubleTag)).collect();
    let obs = observation_from_state(&s).data;
    assert_eq!(field(&obs, "tags")[TagId::DoubleTag.to_index()], 1.0); // 最多 1
    let [a, b] = s.blind_tags;
    assert_eq!(id(&obs, "offered_tag0"), a.map(|t| t.to_index()));
    assert_eq!(id(&obs, "offered_tag1"), b.map(|t| t.to_index()));
    // 打過 Small：只剩 Big 的 Tag
    s.blind_type = Some(BlindType::Small);
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "offered_tag0"), None);
    assert_eq!(id(&obs, "offered_tag1"), b.map(|t| t.to_index()));
    // 接下來是 Boss：都不顯示
    s.blind_type = Some(BlindType::Big);
    let obs = observation_from_state(&s).data;
    assert_eq!((id(&obs, "offered_tag0"), id(&obs, "offered_tag1")), (None, None));
    let _ = BossBlind::TheHook;
}

#[test]
fn open_pack_cards() {
    let mut s = EnvState::new(45);
    s.stage = Stage::Shop;
    crate::service::step::open_pack(&mut s, BoosterPackType::Buffoon, PackSize::Jumbo);
    let mut j = JokerSlot::new(JokerId::Joker);
    j.is_rental = true;
    j.edition = Edition::Foil;
    s.open_pack.as_mut().unwrap().cards = vec![
        crate::service::state::PackCard::Joker(j),
        crate::service::state::PackCard::Consumable(Consumable::Spectral(SpectralId::Hex)),
        crate::service::state::PackCard::Playing(Card::new(1, 2)),
    ];
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "open_pack.kind"), Some(BoosterPackType::Buffoon.to_index()));
    assert_eq!(id(&obs, "open_pack.size"), Some(PackSize::Jumbo.to_index()));
    assert!(close(field(&obs, "open_pack.choose")[0], 0.5));
    assert_eq!(id(&obs, "pack0.joker"), Some(JokerId::Joker.obs_index()));
    // Joker 的標記與 joker_marks 同順序：[Foil, Holo, Poly, Negative, Eternal, Perishable, Rental]
    assert_eq!(field(&obs, "pack0.flags"), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(id(&obs, "pack1.consumable"), Some(Consumable::Spectral(SpectralId::Hex).to_global_index()));
    assert_eq!(field(&obs, "pack1.flags"), &[0.0; 7]);
    assert_eq!(id(&obs, "pack2.rank"), Some(0));
    assert_eq!(id(&obs, "pack2.suit"), Some(2));
    assert_eq!(id(&obs, "pack3.joker"), None);
}

#[test]
fn compact_and_full_convert_both_ways_on_real_states() {
    for seed in 0..40u64 {
        let mut s = blind_state();
        s.money = seed as i64;
        let full = observation_from_state(&s).data;
        let mut c = vec![0.0; COMPACT_OBS_SIZE];
        crate::service::observation::write_compact_observation(&s, &mut c);
        let mut c2 = vec![9.0; COMPACT_OBS_SIZE];
        compress_observation(&full, &mut c2);
        assert_eq!(c, c2);
        assert_eq!(decompress_observation(&c), full);
    }
    // 每個 id 欄位在完整觀測裡最多一個 1
    let full = observation_from_state(&blind_state()).data;
    for f in SCHEMA.iter().filter(|f| f.kind == crate::game::obs_schema::Kind::Id) {
        id(&full, f.name);
    }
}

#[test]
fn face_down_selection_does_not_leak_the_hand_type() {
    let mut s = blind_state();
    s.hand[0].face_down = true; // 一對 K 裡有一張面朝下
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "hand_type"), Some(HandId::HighCard.to_index()));
    s.hand[0].face_down = false;
    let obs = observation_from_state(&s).data;
    assert_eq!(id(&obs, "hand_type"), Some(HandId::Pair.to_index()));
}

#[test]
fn every_voucher_and_tag_has_an_observation_slot() {
    use crate::game::vouchers::VOUCHER_DEFS;
    assert_eq!(VOUCHER_DEFS.len(), VOUCHER_FEATURES);
    assert!(VOUCHER_DEFS.iter().enumerate().all(|(i, d)| d.id.to_index() == i));
    assert!(TagId::all().iter().all(|t| t.to_index() < crate::game::TAG_FEATURES));
}
