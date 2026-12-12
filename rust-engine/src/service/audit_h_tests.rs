//! 稽核 H（商店與經濟）與 J（Voucher）。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::{
    Card, DeckType, Edition, Enhancement, JokerId, JokerSlot, Stage, Stake, VoucherId, ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_REROLL, ACTION_TYPE_SELL_JOKER,
};
use crate::service::state::BoosterPackType;
use crate::service::{execute_step_logic, EnvState};

fn shop(seed: u64) -> EnvState {
    let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::White);
    s.stage = Stage::Shop;
    s.money = 100;
    s.refresh_shop();
    s
}

#[test]
fn h_joker_prices_follow_set_cost() {
    let s = shop(1);
    let mut j = JokerSlot::new(JokerId::Blueprint); // 基礎 $10
    assert_eq!(s.joker_price(&j), 10);
    j.edition = Edition::Foil;
    assert_eq!(s.joker_price(&j), 12);
    j.edition = Edition::Holographic;
    assert_eq!(s.joker_price(&j), 13);
    j.edition = Edition::Polychrome;
    assert_eq!(s.joker_price(&j), 15);
    j.edition = Edition::Base;
    j.is_negative = true;
    assert_eq!(s.joker_price(&j), 15);
    j.is_negative = false;
    j.is_rental = true;
    assert_eq!(s.joker_price(&j), 1);
    // 售價 max(1, ⌊價格/2⌋) + extra_value
    let mut j = JokerSlot::new(JokerId::Joker); // $2
    s.set_joker_sell_value(&mut j);
    assert_eq!(j.sell_value, 1);
    j.extra_value = 3;
    s.set_joker_sell_value(&mut j);
    assert_eq!(j.sell_value, 4);
    // 商店裡的價格都是遊戲公式（沒有亂數加價）
    for seed in 0..100 {
        let s = shop(seed);
        for item in s.shop.items.iter().filter(|i| i.is_joker()) {
            assert_eq!(item.cost, s.joker_price(&item.joker), "{:?}", item.joker.id);
            assert_eq!(item.joker.sell_value, (item.cost / 2).max(1));
        }
    }
}

#[test]
fn h_discount_vouchers_reprice_everything() {
    let mut s = shop(2);
    s.jokers = vec![JokerSlot::new(JokerId::Blueprint), JokerSlot::new(JokerId::Egg)];
    s.jokers[1].extra_value = 6;
    s.reprice_all();
    assert_eq!(s.jokers[0].sell_value, 5);
    assert_eq!(s.jokers[1].sell_value, 2 + 6); // Egg $4 → 2，加上 extra_value
    s.shop_vouchers = vec![VoucherId::ClearanceSale];
    s.ante_voucher = Some(VoucherId::ClearanceSale);
    execute_step_logic(&mut s, ACTION_TYPE_BUY_VOUCHER, 0, &[]);
    assert!(s.voucher_effects.has(VoucherId::ClearanceSale));
    // Blueprint $10 → ⌊10.5 × 0.75⌋ = 7，售價 3；Egg $4 → 3，售價 1 + 6
    assert_eq!(s.jokers[0].sell_value, 3);
    assert_eq!(s.jokers[1].sell_value, 1 + 6);
    for item in &s.shop.items {
        assert_eq!(item.cost, s.shop_item_price(item));
    }
    for p in &s.shop_packs {
        // $4 / $6 / $8 → ⌊(價格 + 0.5) × 0.75⌋ = 3 / 4 / 6
        assert_eq!(p.cost, s.voucher_effects.price(p.base_cost(), 0));
        assert!([3, 4, 6].contains(&p.cost));
    }
    // Voucher 本身 $10 → 7
    assert_eq!(s.voucher_effects.price(10, 0), 7);
}

#[test]
fn h_reroll_cost_follows_the_game() {
    let mut s = shop(3);
    let costs: Vec<i64> = (0..3)
        .map(|_| {
            let c = s.current_reroll_cost();
            execute_step_logic(&mut s, ACTION_TYPE_REROLL, 0, &[]);
            c
        })
        .collect();
    assert_eq!(costs, vec![5, 6, 7]);
    // 新商店歸零
    s.refresh_shop();
    assert_eq!(s.current_reroll_cost(), 5);
    // Reroll Surplus + Glut：$1 起
    s.voucher_effects.grant(VoucherId::RerollSurplus);
    s.voucher_effects.grant(VoucherId::RerollGlut);
    assert_eq!(s.current_reroll_cost(), 1);
    // D6：這家商店 $0 起
    s.shop.d6_this_shop = true;
    assert_eq!(s.current_reroll_cost(), 0);
    execute_step_logic(&mut s, ACTION_TYPE_REROLL, 0, &[]);
    assert_eq!(s.current_reroll_cost(), 1);
    // Chaos the Clown：免費一次，而且不會讓下一次變貴
    let mut s = shop(4);
    s.jokers = vec![JokerSlot::new(JokerId::ChaosTheClown)];
    s.jokers[0].reset_chaos_free_reroll();
    assert_eq!(s.current_reroll_cost(), 0);
    let m = s.money;
    execute_step_logic(&mut s, ACTION_TYPE_REROLL, 0, &[]);
    assert_eq!(s.money, m);
    assert_eq!(s.current_reroll_cost(), 5);
}

#[test]
fn h_shop_pool_excludes_owned_seen_and_gated_jokers() {
    for seed in 0..300 {
        let mut s = shop(seed);
        s.jokers = vec![JokerSlot::new(JokerId::Joker)];
        s.refresh_shop();
        let ids: Vec<JokerId> = s.shop.items.iter().filter(|i| i.is_joker()).map(|i| i.joker.id).collect();
        assert!(!ids.contains(&JokerId::Joker));
        if ids.len() == 2 {
            assert_ne!(ids[0], ids[1]);
        }
        for gated in [JokerId::SteelJoker, JokerId::Stone, JokerId::Lucky_Cat, JokerId::Ticket, JokerId::GlassJoker] {
            assert!(!ids.contains(&gated), "{gated:?} without its enhancement");
        }
    }
    // 牌組裡有 Steel 牌之後 Steel Joker 才會出現
    let mut s = shop(5);
    assert!(s.joker_exclusions(&[]).contains(&JokerId::SteelJoker));
    let mut c = Card::new(5, 0);
    c.enhancement = Enhancement::Steel;
    s.deck.push(c);
    assert!(!s.joker_exclusions(&[]).contains(&JokerId::SteelJoker));
}

#[test]
fn h_created_jokers_roll_editions() {
    // 一般機率：Foil 4%、Holo 2%、Poly 0.6%、Negative 0.3%；Glow Up 讓前三種 ×4
    let count = |s: &mut EnvState| {
        let mut n = [0usize; 4];
        for _ in 0..100_000 {
            let j = s.create_joker(JokerId::Joker);
            if j.is_negative {
                n[3] += 1;
            }
            match j.edition {
                Edition::Foil => n[0] += 1,
                Edition::Holographic => n[1] += 1,
                Edition::Polychrome => n[2] += 1,
                _ => {}
            }
        }
        n.map(|x| x as f64 / 100_000.0)
    };
    let mut s = shop(6);
    let p = count(&mut s);
    assert!((p[0] - 0.02).abs() < 0.003, "{p:?}"); // Foil：0.96–0.98 之間
    assert!((p[1] - 0.014).abs() < 0.003, "{p:?}");
    assert!((p[2] - 0.003).abs() < 0.0015, "{p:?}");
    assert!((p[3] - 0.003).abs() < 0.0015, "{p:?}");
    s.voucher_effects.grant(VoucherId::Hone);
    s.voucher_effects.grant(VoucherId::GlowUp);
    let p = count(&mut s);
    assert!((p[0] - 0.08).abs() < 0.005, "{p:?}");
    assert!((p[1] - 0.056).abs() < 0.005, "{p:?}");
    assert!((p[2] - 0.021).abs() < 0.003, "{p:?}");
    assert!((p[3] - 0.003).abs() < 0.0015, "{p:?}");
}

#[test]
fn j_one_voucher_per_ante() {
    let mut s = shop(7);
    let v = s.shop_vouchers.first().copied();
    assert!(v.is_some());
    for _ in 0..5 {
        s.refresh_shop();
        assert_eq!(s.shop_vouchers.first().copied(), v);
    }
    s.money = 100;
    execute_step_logic(&mut s, ACTION_TYPE_BUY_VOUCHER, 0, &[]);
    assert!(s.voucher_effects.has(v.unwrap()));
    s.refresh_shop();
    assert_eq!(s.shop_vouchers.first().copied(), None);
    // 打過 Boss、結算之後的商店就是新的 Voucher
    s.stage = Stage::PostBlind;
    s.blind_type = Some(crate::game::BlindType::Boss);
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_CASH_OUT, 0, &[]);
    assert_eq!(s.stage, Stage::Shop);
    assert!(s.shop_vouchers.first().copied().is_some());
    assert_ne!(s.shop_vouchers.first().copied(), v);
}

#[test]
fn j_voucher_pool_is_the_games_32() {
    for seed in 0..300 {
        let mut s = shop(seed);
        let v = s.shop_vouchers.first().copied().unwrap();
        assert!(v.is_official());
        assert!(v.prerequisite().is_none(), "{v:?}");
        s.voucher_effects.grant(VoucherId::Telescope);
        s.voucher_effects.grant(VoucherId::Blank);
        for _ in 0..20 {
            let v = VoucherId::random_available(&mut s.rng, &s.voucher_effects.owned).unwrap();
            assert!(v.is_official());
            if let Some(pre) = v.prerequisite() {
                assert!(s.voucher_effects.has(pre));
            }
        }
    }
}

#[test]
fn j_paint_brush_antimatter_astronomer() {
    let mut s = shop(8);
    // 觀測只有 8 格手牌：用 Stuntman（−2）讓上限低於 8 再看 +1
    s.jokers = vec![JokerSlot::new(JokerId::Stuntman)];
    let hs = s.effective_hand_size();
    s.voucher_effects.grant(VoucherId::PaintBrush);
    assert_eq!(s.effective_hand_size(), hs + 1);
    s.joker_slot_limit = 4; // 觀測只有 5 格 Joker：從 4 格開始看 +1
    let js = s.effective_joker_slot_limit();
    s.voucher_effects.grant(VoucherId::Blank);
    assert_eq!(s.effective_joker_slot_limit(), js);
    s.voucher_effects.grant(VoucherId::Antimatter);
    assert_eq!(s.effective_joker_slot_limit(), js + 1);
    // Astronomer：Celestial 卡包免費（買進來之後重新定價）
    let mut s = shop(9);
    s.shop_packs[0] = crate::service::state::BoosterPack::new(BoosterPackType::Celestial, crate::service::state::PackSize::Normal);
    s.shop.items[0].joker = JokerSlot::new(JokerId::Astronomer);
    s.shop.items[0].other = None;
    s.shop.items[0].cost = 8;
    execute_step_logic(&mut s, ACTION_TYPE_BUY_JOKER, 0, &[]);
    assert!(s.jokers.iter().any(|j| j.id == JokerId::Astronomer));
    assert_eq!(s.shop_packs[0].cost, 0);
    // 賣掉之後恢復
    let k = s.jokers.iter().position(|j| j.id == JokerId::Astronomer).unwrap();
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, k as u32, &[]);
    assert_eq!(s.shop_packs[0].cost, 4);
}

#[test]
fn h_tag_freebies_and_astronomer_from_any_source() {
    use crate::game::{Consumable, SpectralId, TarotId, ACTION_TYPE_USE_CONSUMABLE};
    // 版本 Tag 讓第一個商店 Joker 免費：之後重新定價也保持免費
    let mut s = shop(10);
    s.shop.items[0].cost = 0;
    s.shop.items[0].couponed = true;
    s.reprice_all();
    assert_eq!(s.shop.items[0].cost, 0);
    // Judgement 給的 Astronomer 也讓 Celestial 卡包免費；Hex 毀掉之後恢復
    let mut s = shop(11);
    s.shop_packs[0].pack_type = BoosterPackType::Celestial;
    s.reprice_all();
    assert_eq!(s.shop_packs[0].cost, 4);
    s.jokers = vec![JokerSlot::new(JokerId::Astronomer), JokerSlot::new(JokerId::Joker)];
    s.consumables.replace_all(vec![Consumable::Tarot(TarotId::TheHermit)]);
    execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert_eq!(s.shop_packs[0].cost, 0);
    // Hex 只挑沒版本的 Joker：Astronomer 有 Foil，所以 Joker 留下、Astronomer 被摧毀
    s.jokers[0].edition = Edition::Foil;
    s.consumables.replace_all(vec![Consumable::Spectral(SpectralId::Hex)]);
    execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert!(!s.jokers.iter().any(|j| j.id == JokerId::Astronomer));
    assert_eq!(s.shop_packs[0].cost, 4);
}

#[test]
fn h_edition_tags_pick_editionless_jokers_and_wait() {
    use crate::game::{Tag, TagId};
    use crate::service::step::apply_edition_tags;
    let mut s = shop(12);
    s.shop.items.truncate(2);
    for it in &mut s.shop.items {
        it.joker.edition = Edition::Foil;
        it.couponed = false;
        it.other = None;
    }
    s.tags = vec![Tag::new(TagId::NegativeTag)];
    // 都有版本：Tag 留著
    apply_edition_tags(&mut s);
    assert!(!s.tags[0].used);
    assert!(s.shop.items.iter().all(|i| !i.joker.is_negative));
    // 第二張沒有版本：給它
    s.shop.items[1].joker.edition = Edition::Base;
    apply_edition_tags(&mut s);
    assert!(s.tags[0].used);
    assert!(s.shop.items[1].joker.is_negative && s.shop.items[1].cost == 0);
    assert!(!s.shop.items[0].joker.is_negative);
}
