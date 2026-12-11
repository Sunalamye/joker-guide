//! 稽核 K：Tag。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::{
    BlindType, DeckType, JokerId, JokerSlot, Stage, Stake, Tag, TagId, ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SKIP_BLIND,
};
use crate::service::tag_events::{add_tag, after_skip, roll_tag, shop_opened};
use crate::service::{execute_step_logic, EnvState};

/// 從打開的卡包拿第一張拿得到的
fn pick(s: &mut EnvState) {
    let n = s.open_pack.as_ref().map(|p| p.cards.len()).unwrap_or(0);
    for i in 0..n {
        if crate::service::step::pack_card_pickable(s, i) {
            execute_step_logic(s, crate::game::ACTION_TYPE_PICK_PACK_CARD, i as u32, &[]);
            return;
        }
    }
    panic!("nothing pickable");
}

fn st(seed: u64) -> EnvState {
    let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::White);
    s.consumables.items.clear();
    s
}

#[test]
fn k_tag_pool_is_the_games_24_with_min_ante() {
    let mut s = st(1);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..5000 {
        let t = roll_tag(&mut s);
        assert!(t.is_official());
        assert_eq!(t.min_ante(), 1, "{t:?} before ante 2");
        seen.insert(t);
    }
    assert_eq!(seen.len(), 15);
    s.ante = crate::game::Ante::Two;
    for _ in 0..5000 {
        seen.insert(roll_tag(&mut s));
    }
    assert_eq!(seen.len(), 24);
}

#[test]
fn k_blind_tags_are_fixed_for_the_ante() {
    let mut s = st(2);
    s.stage = Stage::PreBlind;
    let t = s.clone();
    execute_step_logic(&mut s, ACTION_TYPE_SKIP_BLIND, 0, &[]);
    let got = s.blind_tags[0];
    // 同一個 Ante，同樣的 Small Blind Tag（換個 rng 也一樣，因為已經擲好）
    let mut u = t.clone();
    u.blind_tags = [got, None];
    u.rng = rand::SeedableRng::seed_from_u64(99);
    execute_step_logic(&mut u, ACTION_TYPE_SKIP_BLIND, 0, &[]);
    assert_eq!(u.last_tag_id, s.last_tag_id);
}

#[test]
fn k_double_tags_copy_the_next_tag() {
    let mut s = st(3);
    add_tag(&mut s, TagId::DoubleTag);
    add_tag(&mut s, TagId::DoubleTag); // Double 不會被 Double 複製
    assert_eq!(s.tags.len(), 2);
    add_tag(&mut s, TagId::CouponTag);
    // 兩張 Double 各複製一份
    assert_eq!(s.tags.iter().filter(|t| t.id == TagId::CouponTag).count(), 3);
    assert!(s.tags.iter().filter(|t| t.id == TagId::DoubleTag).all(|t| t.used));
    // Orbital 的複製品沿用同一個牌型
    add_tag(&mut s, TagId::DoubleTag);
    add_tag(&mut s, TagId::OrbitalTag);
    let hands: Vec<Option<usize>> = s.tags.iter().filter(|t| t.id == TagId::OrbitalTag).map(|t| t.orbital_hand).collect();
    assert_eq!(hands.len(), 2);
    assert_eq!(hands[0], hands[1]);
}

#[test]
fn k_immediate_money_tags() {
    let mut s = st(4);
    s.money = 30;
    s.blinds_skipped = 3;
    s.unused_discards = 7;
    s.hands_played_run = 11;
    for id in [TagId::SpeedTag, TagId::GarbageTag, TagId::HandyTag] {
        s.tags.push(Tag::new(id));
    }
    after_skip(&mut s);
    assert_eq!(s.money, 30 + 15 + 7 + 11);
    // Economy：錢翻倍，最多 +$40
    let mut s = st(5);
    s.money = 12;
    s.tags.push(Tag::new(TagId::EconomyTag));
    after_skip(&mut s);
    assert_eq!(s.money, 24);
    s.money = 70;
    s.tags.push(Tag::new(TagId::EconomyTag));
    after_skip(&mut s);
    assert_eq!(s.money, 110);
    // Orbital：該牌型 +3 級
    let mut s = st(6);
    let mut t = Tag::new(TagId::OrbitalTag);
    t.orbital_hand = Some(4);
    s.tags.push(t);
    after_skip(&mut s);
    assert_eq!(s.hand_levels.get(4), 4);
    // Top-up：最多 2 張 Common
    let mut s = st(7);
    s.jokers = vec![JokerSlot::new(JokerId::Blueprint)];
    s.tags.push(Tag::new(TagId::TopUpTag));
    after_skip(&mut s);
    assert_eq!(s.jokers.len(), 3);
    assert!(s.jokers[1..].iter().all(|j| j.id.rarity() == 1));
}

#[test]
fn k_pack_tags_open_mega_packs_right_away() {
    // Buffoon Tag：Mega Buffoon（4 張選 2）→ 兩張 Joker
    let mut s = st(8);
    s.tags.push(Tag::new(TagId::BuffoonTag));
    after_skip(&mut s);
    // 卡包打開：4 張選 2
    let p = s.open_pack.as_ref().unwrap();
    assert_eq!((p.cards.len(), p.choose_left), (4, 2));
    pick(&mut s);
    pick(&mut s);
    assert!(s.open_pack.is_none());
    assert_eq!(s.jokers.len(), 2);
    // Meteor：Mega Celestial（選 2，當場升級）
    let mut s = st(9);
    s.tags.push(Tag::new(TagId::MeteorTag));
    let before: u32 = (0..13).map(|h| s.hand_levels.get(h)).sum();
    after_skip(&mut s);
    pick(&mut s);
    pick(&mut s);
    let after: u32 = (0..13).map(|h| s.hand_levels.get(h)).sum();
    assert!(after >= before + 2);
    // Standard：Mega Standard（選 2）→ 牌組多 2 張
    let mut s = st(10);
    let n = s.deck.len();
    s.tags.push(Tag::new(TagId::StandardTag));
    after_skip(&mut s);
    pick(&mut s);
    pick(&mut s);
    assert_eq!(s.deck.len(), n + 2);
    // 兩個卡包 Tag：一個關掉後才開下一個
    let mut s = st(12);
    s.tags.push(Tag::new(TagId::StandardTag));
    s.tags.push(Tag::new(TagId::EtherealTag));
    after_skip(&mut s);
    assert_eq!(s.open_pack.as_ref().unwrap().pack_type, crate::service::state::BoosterPackType::Standard);
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_SKIP_PACK, 0, &[]);
    assert_eq!(s.open_pack.as_ref().unwrap().pack_type, crate::service::state::BoosterPackType::Spectral);
    // Spectral 卡包會發一手牌（給 Spectral 用），跳過後收回牌組
    assert!(!s.hand.is_empty());
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_SKIP_PACK, 0, &[]);
    assert!(s.open_pack.is_none() && s.hand.is_empty());
    // Boss Tag：重抽 Boss
    let mut s = st(11);
    s.roll_upcoming_boss();
    s.tags.push(Tag::new(TagId::BossTag));
    after_skip(&mut s);
    assert!(s.tags[0].used);
    assert!(s.upcoming_boss.is_some());
}

#[test]
fn k_shop_tags() {
    // Uncommon / Rare：第一個商店格換成免費的該稀有度 Joker
    let mut s = st(12);
    s.stage = Stage::Shop;
    s.refresh_shop();
    s.tags = vec![Tag::new(TagId::RareTag), Tag::new(TagId::UncommonTag)];
    shop_opened(&mut s);
    assert_eq!(s.shop.items[0].joker.id.rarity(), 3);
    assert_eq!(s.shop.items[1].joker.id.rarity(), 2);
    assert!(s.shop.items.iter().all(|i| i.cost == 0 && i.couponed));
    // Voucher Tag：商店同時多一張 Voucher
    let mut s = st(13);
    s.stage = Stage::Shop;
    s.money = 100;
    s.refresh_shop();
    let first = s.shop_vouchers.first().copied().unwrap();
    // 兩張 Voucher Tag（例如 Double Tag 複製的）：兩張額外的 Voucher，依序顯示
    s.tags = vec![Tag::new(TagId::VoucherTag), Tag::new(TagId::VoucherTag)];
    shop_opened(&mut s);
    assert_eq!(s.shop_vouchers.len(), 3);
    let (second, third) = (s.shop_vouchers[1], s.shop_vouchers[2]);
    assert!(first != second && first != third && second != third);
    // 買第三格那張（Tag 加的），原本那張還在
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_BUY_VOUCHER, 2, &[]);
    assert!(s.voucher_effects.has(third));
    assert_eq!(s.shop_vouchers, vec![first, second]);
    assert!(!s.ante_voucher_bought);
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_BUY_VOUCHER, 0, &[]);
    assert!(s.ante_voucher_bought);
    assert_eq!(s.shop_vouchers, vec![second]);
    // 高 Stake：Tag 給的商店 Joker 也擲貼紙
    let mut e = 0;
    for seed in 0..200 {
        let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::Gold);
        s.stage = Stage::Shop;
        s.refresh_shop();
        s.tags = vec![Tag::new(TagId::UncommonTag)];
        shop_opened(&mut s);
        let j = &s.shop.items[0].joker;
        assert_eq!(s.shop.items[0].cost, 0);
        if j.is_eternal || j.is_perishable || j.is_rental {
            e += 1;
        }
    }
    assert!(e > 50, "{e}");
}

#[test]
fn k_juggle_tag_is_one_round() {
    let mut s = st(14);
    s.stage = Stage::PreBlind;
    s.jokers = vec![JokerSlot::new(JokerId::Stuntman)]; // 6 張
    let hs = s.effective_hand_size();
    s.tags.push(Tag::new(TagId::JuggleTag));
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.blind_type, Some(BlindType::Small));
    assert_eq!(s.effective_hand_size(), hs + 3);
    crate::service::step::end_of_round_jokers(&mut s);
    assert_eq!(s.effective_hand_size(), hs);
}
