//! 稽核 I：卡包。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::{
    Consumable, DeckType, Enhancement, HandId, JokerId, JokerSlot, PlanetId, Seal, SpectralId, Stage, Stake,
    TarotId, VoucherId, ACTION_TYPE_BUY_PACK,
};
use crate::service::state::{BoosterPack, BoosterPackType, PackCard};
use crate::service::{execute_step_logic, EnvState};

fn st(seed: u64) -> EnvState {
    let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::White);
    s.stage = Stage::Shop;
    s.money = 100;
    s
}

#[test]
fn i_pack_kinds_follow_the_game_weights() {
    let mut s = st(1);
    let mut n = [0usize; 5];
    for _ in 0..40_000 {
        let p = BoosterPack::random(&mut s.rng);
        n[match p.pack_type {
            BoosterPackType::Arcana => 0,
            BoosterPackType::Celestial => 1,
            BoosterPackType::Spectral => 2,
            BoosterPackType::Standard => 3,
            BoosterPackType::Buffoon => 4,
        }] += 1;
    }
    let total = 6.5 * 3.0 + 1.95 + 0.97;
    for (k, w) in [(0, 6.5), (1, 6.5), (2, 0.97), (3, 6.5), (4, 1.95)] {
        let p = n[k] as f64 / 40_000.0;
        assert!((p - w / total).abs() < 0.01, "{k}: {p}");
    }
    // 第一家商店的第一個卡包是 Buffoon；之後不再強制
    let mut s = st(2);
    s.refresh_shop();
    assert_eq!(s.shop_packs[0].pack_type, BoosterPackType::Buffoon);
    assert!(s.first_shop_buffoon);
    let sizes: Vec<usize> = [BoosterPackType::Arcana, BoosterPackType::Spectral, BoosterPackType::Buffoon]
        .iter()
        .map(|&t| BoosterPack { pack_size: crate::service::state::PackSize::Normal, pack_type: t, cost: 4, couponed: false }.size())
        .collect();
    assert_eq!(sizes, vec![3, 2, 2]);
}

#[test]
fn i_consumable_packs_follow_the_pool() {
    let mut souls = 0;
    let mut spectrals = 0;
    let mut total = 0;
    for seed in 0..4000 {
        let mut s = st(seed);
        s.consumables.replace_all(vec![Consumable::Tarot(TarotId::TheHermit)]);
        if seed % 2 == 0 {
            s.voucher_effects.grant(VoucherId::CrystalBall);
            s.voucher_effects.grant(VoucherId::OmenGlobe);
        }
        let cards = s.roll_pack_contents(BoosterPackType::Arcana, 3);
        assert_eq!(cards.len(), 3);
        let cs: Vec<Consumable> = cards.iter().map(|c| if let PackCard::Consumable(c) = c { *c } else { panic!() }).collect();
        for (i, c) in cs.iter().enumerate() {
            assert_ne!(*c, Consumable::Tarot(TarotId::TheHermit)); // 已持有的不會出現
            assert!(!cs[..i].contains(c)); // 同一包不重複
            match c {
                Consumable::Spectral(SpectralId::TheSoul) => souls += 1,
                Consumable::Spectral(_) => {
                    assert_eq!(seed % 2, 0, "Spectral in an Arcana pack only with Omen Globe");
                    spectrals += 1;
                }
                _ => {}
            }
            total += 1;
        }
    }
    // Omen Globe：每張 20%（只有一半的局有）；The Soul 約 0.3%
    let p = spectrals as f64 / (total as f64 / 2.0);
    assert!((p - 0.2).abs() < 0.02, "{p}");
    let q = souls as f64 / total as f64;
    assert!(q > 0.0005 && q < 0.006, "{q}");
}

#[test]
fn i_telescope_gives_the_most_played_planet() {
    let mut s = st(3);
    s.voucher_effects.grant(VoucherId::Telescope);
    // 沒打過任何牌型：照池抽
    assert_eq!(s.most_played_planet(), None);
    s.hand_type_counts[HandId::Pair.to_index()] = 3;
    s.hand_type_counts[HandId::Flush.to_index()] = 3;
    // 同票取牌型表中較高的（Flush 在 Pair 之前）
    assert_eq!(s.most_played_planet(), Some(PlanetId::Jupiter));
    for _ in 0..50 {
        let cards = s.roll_pack_contents(BoosterPackType::Celestial, 3);
        assert!(matches!(cards[0], PackCard::Consumable(Consumable::Planet(PlanetId::Jupiter))));
        for c in &cards[1..] {
            // Planet X / Ceres / Eris 沒打過不會出現
            if let PackCard::Consumable(Consumable::Planet(p)) = c {
                assert!(!matches!(p, PlanetId::PlanetX | PlanetId::Ceres | PlanetId::Eris));
            }
        }
    }
}

#[test]
fn i_standard_cards_follow_the_game_odds() {
    let mut s = st(4);
    let n = 60_000;
    let (mut enh, mut stone, mut seal, mut red, mut foil, mut holo, mut poly) = (0, 0, 0, 0, 0, 0, 0);
    for _ in 0..n {
        let c = s.roll_standard_card();
        if c.enhancement != Enhancement::None {
            enh += 1;
        }
        if c.enhancement == Enhancement::Stone {
            stone += 1;
        }
        if c.seal != Seal::None {
            seal += 1;
        }
        if c.seal == Seal::Red {
            red += 1;
        }
        match c.edition {
            crate::game::Edition::Foil => foil += 1,
            crate::game::Edition::Holographic => holo += 1,
            crate::game::Edition::Polychrome => poly += 1,
            _ => {}
        }
    }
    let f = |x: i32| x as f64 / n as f64;
    assert!((f(enh) - 0.4).abs() < 0.01);
    assert!((f(stone) - 0.05).abs() < 0.005);
    assert!((f(seal) - 0.2).abs() < 0.01);
    assert!((f(red) - 0.05).abs() < 0.005);
    assert!((f(foil) - 0.04).abs() < 0.005);
    assert!((f(holo) - 0.028).abs() < 0.004);
    assert!((f(poly) - 0.012).abs() < 0.003);
}

#[test]
fn i_buffoon_and_celestial_packs() {
    for seed in 0..200 {
        let mut s = st(seed);
        s.jokers = vec![JokerSlot::new(JokerId::Joker)];
        let cards = s.roll_pack_contents(BoosterPackType::Buffoon, 2);
        let ids: Vec<JokerId> = cards.iter().map(|c| if let PackCard::Joker(j) = c { j.id } else { panic!() }).collect();
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1]);
        assert!(!ids.contains(&JokerId::Joker));
    }
    // Celestial 卡包的 Planet 當場用掉，不佔消耗品格
    let mut s = st(5);
    s.shop_packs = vec![BoosterPack { pack_size: crate::service::state::PackSize::Normal, pack_type: BoosterPackType::Celestial, cost: 4, couponed: false }];
    let before: u32 = (0..13).map(|h| s.hand_levels.get(h)).sum();
    execute_step_logic(&mut s, ACTION_TYPE_BUY_PACK, 0, &[]);
    // 0.3：卡包打開後要選一張（或跳過）
    assert!(s.open_pack.is_some());
    assert_eq!(s.open_pack.as_ref().unwrap().cards.len(), 3);
    execute_step_logic(&mut s, crate::game::ACTION_TYPE_PICK_PACK_CARD, 0, &[]);
    assert!(s.open_pack.is_none());
    let after: u32 = (0..13).map(|h| s.hand_levels.get(h)).sum();
    assert!(after == before + 1 || after == before + 12, "{before} {after}"); // Black Hole 也可能
    assert!(s.consumables.items().is_empty());
}
