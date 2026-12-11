//! 稽核 G：消耗品（Tarot、Planet、Spectral）。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::{
    BlindType, Card, Consumable, DeckType, Edition, Enhancement, JokerId, JokerSlot, PlanetId, Seal,
    SpectralId, Stage, Stake, TarotId, ACTION_TYPE_USE_CONSUMABLE,
};
use crate::service::action_mask::consumable_usable;
use crate::service::{execute_step_logic, ConsumableKind, EnvState};

fn hand(rs: &[(u8, u8)]) -> Vec<Card> {
    rs.iter().map(|&(r, s)| Card::new(r, s)).collect()
}

/// Blind 中、手上 8 張、指定的消耗品與 Joker
fn blind(cons: &[Consumable], jokers: &[JokerId]) -> EnvState {
    let mut s = EnvState::new_with_config(21, DeckType::Red, Stake::White);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.hand = hand(&[(2, 0), (5, 1), (7, 2), (9, 3), (11, 0), (12, 1), (13, 2), (1, 3)]);
    s.consumables.replace_all(cons.to_vec());
    s.jokers = jokers.iter().map(|&j| JokerSlot::new(j)).collect();
    s
}

fn use_slot(s: &mut EnvState, slot: usize, mask: u32) -> bool {
    s.selected_mask = mask;
    let before = s.consumables.items().len();
    execute_step_logic(s, ACTION_TYPE_USE_CONSUMABLE, slot as u32, &[]);
    s.consumables.items().len() < before || s.last_consumable_id >= 0
}

fn usable(s: &EnvState, c: Consumable, mask: u32, in_hand: bool) -> bool {
    let mut t = s.clone();
    t.selected_mask = mask;
    consumable_usable(&c, &t, in_hand)
}

#[test]
fn g_selection_limits_follow_the_game() {
    let s = blind(&[], &[]);
    let t = |id| Consumable::Tarot(id);
    // 上限 1：Lovers / Chariot / Justice / Devil / Tower
    for id in [TarotId::TheLovers, TarotId::TheChariot, TarotId::Justice, TarotId::TheDevil, TarotId::TheTower] {
        assert!(usable(&s, t(id), 0b1, true), "{id:?}");
        assert!(!usable(&s, t(id), 0b11, true), "{id:?}");
    }
    // 上限 2：Magician / Empress / Hierophant / Strength / Hanged Man
    for id in [TarotId::TheMagician, TarotId::TheEmpress, TarotId::TheHierophant, TarotId::Strength, TarotId::TheHangedMan] {
        assert!(usable(&s, t(id), 0b11, true), "{id:?}");
        assert!(!usable(&s, t(id), 0b111, true), "{id:?}");
    }
    // 上限 3：花色牌
    assert!(usable(&s, t(TarotId::TheStar), 0b111, true));
    assert!(!usable(&s, t(TarotId::TheStar), 0b1111, true));
    // Death 剛好 2 張
    assert!(!usable(&s, t(TarotId::Death), 0b1, true));
    assert!(usable(&s, t(TarotId::Death), 0b11, true));
    assert!(!usable(&s, t(TarotId::Death), 0b111, true));
    // 選牌型 Spectral 剛好 1 張
    for id in [SpectralId::Talisman, SpectralId::DejaVu, SpectralId::Trance, SpectralId::Medium, SpectralId::Cryptid] {
        assert!(usable(&s, Consumable::Spectral(id), 0b1, true), "{id:?}");
        assert!(!usable(&s, Consumable::Spectral(id), 0b11, true), "{id:?}");
    }
    // 沒有選牌時都不能用
    assert!(!usable(&s, t(TarotId::TheLovers), 0, true));
    // 商店裡（沒有手牌）不能用選牌型、也不能用 Familiar / Sigil 這類動手牌的
    assert!(!usable(&s, t(TarotId::TheLovers), 0b1, false));
    assert!(!usable(&s, Consumable::Spectral(SpectralId::Sigil), 0, false));
    assert!(usable(&s, t(TarotId::TheHermit), 0, false));
    // Familiar 等要手上多於 1 張
    let mut one = s.clone();
    one.hand.truncate(1);
    assert!(!usable(&one, Consumable::Spectral(SpectralId::Familiar), 0, true));
    assert!(usable(&s, Consumable::Spectral(SpectralId::Familiar), 0, true));
    // Aura：剛好 1 張且沒有版本
    let mut ed = s.clone();
    ed.hand[0].edition = Edition::Foil;
    assert!(!usable(&ed, Consumable::Spectral(SpectralId::Aura), 0b1, true));
    assert!(usable(&ed, Consumable::Spectral(SpectralId::Aura), 0b10, true));
}

#[test]
fn g_joker_targets_and_room() {
    let mut s = blind(&[], &[JokerId::Joker]);
    // Wheel / Ectoplasm / Hex 要有沒版本的 Joker
    for c in [
        Consumable::Tarot(TarotId::TheWheelOfFortune),
        Consumable::Spectral(SpectralId::Ectoplasm),
        Consumable::Spectral(SpectralId::Hex),
    ] {
        assert!(usable(&s, c, 0, false));
    }
    s.jokers[0].edition = Edition::Holographic;
    for c in [
        Consumable::Tarot(TarotId::TheWheelOfFortune),
        Consumable::Spectral(SpectralId::Ectoplasm),
        Consumable::Spectral(SpectralId::Hex),
    ] {
        assert!(!usable(&s, c, 0, false));
    }
    // Ankh 要有空位
    assert!(usable(&s, Consumable::Spectral(SpectralId::Ankh), 0, false));
    while s.jokers.len() < s.effective_joker_slot_limit() {
        s.jokers.push(JokerSlot::new(JokerId::Egg));
    }
    assert!(!usable(&s, Consumable::Spectral(SpectralId::Ankh), 0, false));
    assert!(!usable(&s, Consumable::Tarot(TarotId::Judgement), 0, false));
    assert!(!usable(&s, Consumable::Spectral(SpectralId::Wraith), 0, false));
}

#[test]
fn g_the_fool_cannot_follow_the_fool() {
    let mut s = blind(&[Consumable::Planet(PlanetId::Pluto), Consumable::Tarot(TarotId::TheFool)], &[]);
    assert!(!usable(&s, Consumable::Tarot(TarotId::TheFool), 0, true)); // 還沒用過任何 Tarot/Planet
    assert!(use_slot(&mut s, 0, 0)); // Pluto
    assert!(use_slot(&mut s, 0, 0)); // Fool → Pluto
    assert_eq!(s.consumables.items(), vec![Consumable::Planet(PlanetId::Pluto)]);
    assert_eq!(s.last_used_consumable, Some(Consumable::Tarot(TarotId::TheFool)));
    s.consumables.add_from_pack(Consumable::Tarot(TarotId::TheFool));
    assert!(!usable(&s, Consumable::Tarot(TarotId::TheFool), 0, true));
    // Spectral 不改「最後一張」
    let mut s = blind(&[Consumable::Tarot(TarotId::TheHermit), Consumable::Spectral(SpectralId::BlackHole)], &[]);
    use_slot(&mut s, 0, 0);
    use_slot(&mut s, 0, 0);
    assert_eq!(s.last_used_consumable, Some(Consumable::Tarot(TarotId::TheHermit)));
}

#[test]
fn g_familiar_grim_incantation_destroy_a_random_card_and_add_to_the_hand() {
    for (id, ranks, n) in [
        (SpectralId::Familiar, vec![11u8, 12, 13], 3),
        (SpectralId::Grim, vec![1], 2),
        (SpectralId::Incantation, vec![2, 3, 4, 5, 6, 7, 8, 9, 10], 4),
    ] {
        for seed in 0..20 {
            let mut s = blind(&[Consumable::Spectral(id)], &[JokerId::Hologram]);
            s.rng = rand::SeedableRng::seed_from_u64(seed);
            s.hand.truncate(5);
            let before: Vec<Card> = s.hand.clone();
            assert!(use_slot(&mut s, 0, 0));
            assert_eq!(s.hand.len(), 5 - 1 + n);
            // 留下的 4 張是原本的牌；新牌點數對、強化不是 Stone 也不是無強化
            let kept = s.hand[..4].to_vec();
            assert!(kept.iter().all(|c| before.contains(c)));
            for c in &s.hand[4..] {
                assert!(ranks.contains(&c.rank), "{id:?} {c:?}");
                assert!(c.enhancement != Enhancement::Stone && c.enhancement != Enhancement::None);
            }
            assert_eq!(s.jokers[0].ab.x_mult, 1.0 + 0.25 * n as f64);
        }
    }
}

#[test]
fn g_immolate_cryptid_sigil_ouija() {
    // Immolate：隨機 5 張，+$20，不需要選牌
    let mut s = blind(&[Consumable::Spectral(SpectralId::Immolate)], &[]);
    let m = s.money;
    assert!(use_slot(&mut s, 0, 0));
    assert_eq!(s.hand.len(), 3);
    assert_eq!(s.money, m + 20);
    // Cryptid：兩張複製放進手牌，Hologram +0.5
    let mut s = blind(&[Consumable::Spectral(SpectralId::Cryptid)], &[JokerId::Hologram]);
    s.hand.truncate(5);
    s.hand[2].seal = Seal::Red;
    let c = s.hand[2];
    assert!(use_slot(&mut s, 0, 0b100));
    assert_eq!(s.hand.len(), 7);
    assert_eq!(s.hand.iter().filter(|x| **x == c).count(), 3);
    assert_eq!(s.jokers[0].ab.x_mult, 1.5);
    // Ouija：全部同點數，手牌上限 −1
    let mut s = blind(&[Consumable::Spectral(SpectralId::Ouija)], &[]);
    let hs = s.effective_hand_size();
    assert!(use_slot(&mut s, 0, 0));
    assert!(s.hand.iter().all(|c| c.rank == s.hand[0].rank));
    assert_eq!(s.effective_hand_size(), hs - 1);
}

#[test]
fn g_ectoplasm_takes_one_more_hand_size_each_time() {
    let mut s = blind(
        &[Consumable::Spectral(SpectralId::Ectoplasm), Consumable::Spectral(SpectralId::Ectoplasm)],
        &[JokerId::Joker, JokerId::Egg, JokerId::Banner],
    );
    s.jokers[1].edition = Edition::Foil;
    let hs = s.effective_hand_size();
    assert!(use_slot(&mut s, 0, 0));
    assert_eq!(s.effective_hand_size(), hs - 1);
    assert!(use_slot(&mut s, 0, 0));
    assert_eq!(s.effective_hand_size(), hs - 3);
    // 只會選沒有版本的 Joker
    assert_eq!(s.jokers[1].edition, Edition::Foil);
    assert!(!s.jokers[1].is_negative);
    assert!(s.jokers[0].is_negative && s.jokers[2].is_negative);
}

#[test]
fn g_hex_and_wheel_pick_editionless_jokers() {
    for seed in 0..20 {
        let mut s = blind(&[Consumable::Spectral(SpectralId::Hex)], &[JokerId::Joker, JokerId::Egg, JokerId::Banner]);
        s.rng = rand::SeedableRng::seed_from_u64(seed);
        s.jokers[0].edition = Edition::Foil;
        s.jokers[0].is_eternal = true;
        assert!(use_slot(&mut s, 0, 0));
        // Eternal 的留下，另一張沒版本的變 Polychrome
        assert_eq!(s.jokers.len(), 2);
        assert_eq!(s.jokers[0].edition, Edition::Foil);
        assert_eq!(s.jokers[1].edition, Edition::Polychrome);
    }
    // Wheel of Fortune：1/4，Oops! All 6s 加倍
    let wheel = |jokers: &[JokerId], roll: f64| {
        let mut s = blind(&[Consumable::Tarot(TarotId::TheWheelOfFortune)], jokers);
        s.fixed_roll = Some(roll);
        use_slot(&mut s, 0, 0);
        s.jokers.iter().any(|j| j.edition != Edition::Base)
    };
    assert!(wheel(&[JokerId::Joker], 0.2));
    assert!(!wheel(&[JokerId::Joker], 0.3));
    assert!(wheel(&[JokerId::Joker, JokerId::OopsAll6s], 0.3));
}

#[test]
fn g_guaranteed_editions_are_half_foil() {
    let mut s = blind(&[], &[]);
    let (mut f, mut h, mut p) = (0, 0, 0);
    for _ in 0..20000 {
        match s.roll_guaranteed_edition() {
            Edition::Foil => f += 1,
            Edition::Holographic => h += 1,
            Edition::Polychrome => p += 1,
            e => panic!("{e:?}"),
        }
    }
    assert!((f as f64 / 20000.0 - 0.50).abs() < 0.015);
    assert!((h as f64 / 20000.0 - 0.35).abs() < 0.015);
    assert!((p as f64 / 20000.0 - 0.15).abs() < 0.015);
}

#[test]
fn g_created_consumables_follow_the_pool() {
    // Emperor：不會產生自己或已持有的 Tarot（Showman 例外）；兩張不重複
    for seed in 0..200 {
        let mut s = blind(&[Consumable::Tarot(TarotId::TheEmperor)], &[]);
        s.rng = rand::SeedableRng::seed_from_u64(seed);
        assert!(use_slot(&mut s, 0, 0));
        assert_eq!(s.consumables.items().len(), 2);
        assert!(!s.consumables.items().contains(&Consumable::Tarot(TarotId::TheEmperor)));
        assert_ne!(s.consumables.items()[0], s.consumables.items()[1]);
    }
    // Planet X / Ceres / Eris 要先打過對應牌型
    let mut s = blind(&[], &[]);
    let pool = s.consumable_pool(ConsumableKind::Planet, &[]);
    assert_eq!(pool.len(), 9);
    s.hand_type_counts[crate::game::HandId::FiveKind.to_index()] = 1;
    assert_eq!(s.consumable_pool(ConsumableKind::Planet, &[]).len(), 10);
    assert!(s.consumable_pool(ConsumableKind::Planet, &[]).contains(&Consumable::Planet(PlanetId::PlanetX)));
    // Spectral 池不含 Black Hole / The Soul
    let sp = s.consumable_pool(ConsumableKind::Spectral, &[]);
    assert_eq!(sp.len(), 16);
    assert!(!sp.contains(&Consumable::Spectral(SpectralId::BlackHole)));
    assert!(!sp.contains(&Consumable::Spectral(SpectralId::TheSoul)));
    // Showman：可以重複
    let mut s = blind(&[Consumable::Tarot(TarotId::TheHermit)], &[JokerId::Ring_Master]);
    assert!(s.consumable_pool(ConsumableKind::Tarot, &[]).contains(&Consumable::Tarot(TarotId::TheHermit)));
    s.jokers.clear();
    assert!(!s.consumable_pool(ConsumableKind::Tarot, &[]).contains(&Consumable::Tarot(TarotId::TheHermit)));
}

#[test]
fn g_black_hole_wraith_soul() {
    let mut s = blind(&[Consumable::Spectral(SpectralId::BlackHole)], &[]);
    assert!(use_slot(&mut s, 0, 0));
    for i in 0..13 {
        assert_eq!(s.hand_levels.get(i), if i == 9 { 1 } else { 2 }, "{i}");
    }
    // Wraith：一張沒持有的 Rare，錢歸 0
    for seed in 0..50 {
        let mut s = blind(&[Consumable::Spectral(SpectralId::Wraith)], &[JokerId::Blueprint]);
        s.rng = rand::SeedableRng::seed_from_u64(seed);
        s.money = 37;
        assert!(use_slot(&mut s, 0, 0));
        assert_eq!(s.money, 0);
        assert_eq!(s.jokers.len(), 2);
        assert_eq!(s.jokers[1].id.rarity(), 3);
        assert_ne!(s.jokers[1].id, JokerId::Blueprint);
    }
    let mut s = blind(&[Consumable::Spectral(SpectralId::TheSoul)], &[]);
    assert!(use_slot(&mut s, 0, 0));
    assert_eq!(s.jokers[0].id.rarity(), 4);
}

#[test]
fn g_strength_death_hermit_temperance() {
    // Strength：K → A、A → 2、5 → 6
    let mut s = blind(&[Consumable::Tarot(TarotId::Strength)], &[]);
    s.hand = hand(&[(13, 0), (1, 1), (5, 2)]);
    assert!(use_slot(&mut s, 0, 0b011));
    assert_eq!((s.hand[0].rank, s.hand[1].rank, s.hand[2].rank), (1, 2, 5));
    // Death：左邊那張變成右邊那張的複製
    let mut s = blind(&[Consumable::Tarot(TarotId::Death)], &[]);
    s.hand = hand(&[(3, 0), (9, 2), (12, 1)]);
    s.hand[2].enhancement = Enhancement::Glass;
    assert!(use_slot(&mut s, 0, 0b101));
    assert_eq!(s.hand[0], s.hand[2]);
    assert_eq!(s.hand[1].rank, 9);
    // Hermit：錢翻倍，最多 +$20
    let mut s = blind(&[Consumable::Tarot(TarotId::TheHermit)], &[]);
    s.money = 13;
    assert!(use_slot(&mut s, 0, 0));
    assert_eq!(s.money, 26);
    let mut s = blind(&[Consumable::Tarot(TarotId::TheHermit)], &[]);
    s.money = 45;
    use_slot(&mut s, 0, 0);
    assert_eq!(s.money, 65);
    // Temperance：Joker 售價總和，最多 $50
    let mut s = blind(&[Consumable::Tarot(TarotId::Temperance)], &[JokerId::Joker, JokerId::Blueprint]);
    let total: i64 = s.jokers.iter().map(|j| j.sell_value).sum();
    let m = s.money;
    use_slot(&mut s, 0, 0);
    assert_eq!(s.money, m + total.min(50));
}

#[test]
fn g_secret_planets_level_their_own_hands() {
    use crate::game::HandId;
    for (p, h) in [(PlanetId::PlanetX, HandId::FiveKind), (PlanetId::Ceres, HandId::FlushHouse), (PlanetId::Eris, HandId::FlushFive)] {
        let mut s = blind(&[Consumable::Planet(p)], &[]);
        assert!(use_slot(&mut s, 0, 0));
        assert_eq!(s.hand_levels.get(h.to_index()), 2, "{p:?}");
        assert_eq!(s.hand_levels.get(9), 1);
        assert_eq!(PlanetId::from_hand_type_index(h.to_index()), Some(p));
    }
}

#[test]
fn g_negative_jokers_have_an_edition() {
    let mut s = blind(&[Consumable::Spectral(SpectralId::Ectoplasm)], &[JokerId::Joker]);
    s.jokers[0].is_negative = true;
    for c in [
        Consumable::Spectral(SpectralId::Ectoplasm),
        Consumable::Spectral(SpectralId::Hex),
        Consumable::Tarot(TarotId::TheWheelOfFortune),
    ] {
        assert!(!usable(&s, c, 0, false), "{c:?}");
    }
    let hs = s.effective_hand_size();
    assert!(!use_slot(&mut s, 0, 0));
    assert_eq!(s.effective_hand_size(), hs);
}
