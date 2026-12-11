//! 稽核 A（牌組、Stake、貼紙）與 B（Ante、Blind、Boss 選擇、無盡模式）。
//! 來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。
//! 測試名稱對應 docs/AUDIT_FULL.md 的 test 欄。

use rand::{Rng, SeedableRng};

use crate::game::blinds::{ante_base_chips, endless_base_chips};
use crate::game::{
    Ante, BlindType, BossBlind, Card, DeckType, Enhancement, Stake, TarotId, VoucherId, ACTION_TYPE_SELECT_BLIND,
};
use crate::service::state::EnvState;

// ---------------------------------------------------------------- B: Ante / Blind

#[test]
fn b_ante_base_chips_white_green_purple() {
    let white = [300, 800, 2_000, 5_000, 11_000, 20_000, 35_000, 50_000];
    let green = [300, 900, 2_600, 8_000, 20_000, 36_000, 60_000, 100_000];
    let purple = [300, 1_000, 3_200, 9_000, 25_000, 60_000, 110_000, 200_000];
    for (scaling, table) in [(0u8, white), (1, green), (2, purple)] {
        for (i, want) in table.iter().enumerate() {
            assert_eq!(ante_base_chips(i as i32 + 1, scaling), *want as f64, "scaling {scaling} ante {}", i + 1);
        }
        assert_eq!(ante_base_chips(0, scaling), 100.0);
        assert_eq!(ante_base_chips(-2, scaling), 100.0);
    }
}

#[test]
fn b_stake_selects_the_ante_table() {
    assert_eq!(Stake::White.ante_scaling(), 0);
    assert_eq!(Stake::Red.ante_scaling(), 0);
    for s in [Stake::Green, Stake::Black, Stake::Blue] {
        assert_eq!(s.ante_scaling(), 1);
    }
    for s in [Stake::Purple, Stake::Orange, Stake::Gold] {
        assert_eq!(s.ante_scaling(), 2);
    }
    // 遊戲沒有「+25%」這種倍數
    for s in Stake::all() {
        assert_eq!(s.score_multiplier(), 1.0);
    }
}

/// 無盡模式：wiki 表的 Ante 9–38（兩位有效數字），Ante 39 超過 f64 上限
#[test]
fn b_endless_scaling_matches_wiki_table() {
    let wiki: [(i32, f64); 30] = [
        (9, 1.1e5), (10, 5.6e5), (11, 7.2e6), (12, 3.0e8), (13, 4.7e10), (14, 2.9e13), (15, 7.7e16), (16, 8.6e20),
        (17, 4.2e25), (18, 9.2e30), (19, 9.2e36), (20, 4.3e43), (21, 9.7e50), (22, 1.0e59), (23, 5.8e67),
        (24, 1.6e77), (25, 2.4e87), (26, 1.9e98), (27, 8.4e109), (28, 2.0e122), (29, 2.7e135), (30, 2.1e149),
        (31, 9.9e163), (32, 2.7e179), (33, 4.4e195), (34, 4.4e212), (35, 2.8e230), (36, 1.1e249), (37, 2.7e268),
        (38, 4.5e288),
    ];
    for (ante, want) in wiki {
        let got = ante_base_chips(ante, 0);
        assert!(((got - want) / want).abs() < 1e-9, "ante {ante}: got {got:e}, wiki {want:e}");
    }
    assert!(ante_base_chips(39, 0).is_infinite());
    assert!(endless_base_chips(100_000.0, 39).is_infinite()); // Green 的 Ante 39 也溢位
}

#[test]
fn b_blind_multipliers() {
    assert_eq!(BlindType::Small.score_multiplier(), 1.0);
    assert_eq!(BlindType::Big.score_multiplier(), 1.5);
    for b in BossBlind::regular_bosses().iter().chain(BossBlind::showdown_bosses()) {
        let want = match b {
            BossBlind::TheNeedle => 1.0,
            BossBlind::TheWall => 4.0,
            BossBlind::VioletVessel => 6.0,
            _ => 2.0,
        };
        assert_eq!(b.score_multiplier(), want, "{b:?}");
    }
}

#[test]
fn b_required_score_uses_stake_table_and_plasma() {
    let mut s = EnvState::new_with_config(1, DeckType::Red, Stake::Purple);
    s.ante = Ante::Four;
    s.blind_type = Some(BlindType::Big);
    assert_eq!(s.required_score(), 13_500.0); // 9,000 × 1.5
    let mut p = EnvState::new_with_config(1, DeckType::Plasma, Stake::White);
    p.ante = Ante::One;
    p.blind_type = Some(BlindType::Small);
    assert_eq!(p.required_score(), 600.0); // Plasma Deck: X2 base blind size
}

#[test]
fn b_blind_cash_rewards_and_red_stake_rule() {
    assert_eq!(BlindType::Small.reward_for(None), 3);
    assert_eq!(BlindType::Big.reward_for(None), 4);
    assert_eq!(BlindType::Boss.reward_for(Some(BossBlind::TheHook)), 5);
    for b in BossBlind::showdown_bosses() {
        assert_eq!(BlindType::Boss.reward_for(Some(*b)), 8);
    }
    assert!(Stake::White.small_blind_gives_reward());
    for s in &Stake::all()[1..] {
        assert!(!s.small_blind_gives_reward(), "{s:?}");
    }
}

#[test]
fn b_boss_min_antes_and_ante1_pool() {
    let ante1: Vec<BossBlind> = BossBlind::regular_bosses().iter().copied().filter(|b| b.min_ante() <= 1).collect();
    // 遊戲 Ante 1 有 8 個 Boss（Hook, Club, Psychic, Goad, Window, Manacle, Pillar, Head）
    assert_eq!(ante1.len(), 8);
    assert_eq!(BossBlind::TheEye.min_ante(), 3);
    assert_eq!(BossBlind::ThePlant.min_ante(), 4);
    assert_eq!(BossBlind::TheSerpent.min_ante(), 5);
    assert_eq!(BossBlind::TheOx.min_ante(), 6);
    assert_eq!(BossBlind::TheWall.min_ante(), 2);
}

#[test]
fn b_boss_selection_respects_min_ante_showdown_and_no_repeats() {
    for seed in 0..50u64 {
        let mut s = EnvState::new(seed);
        // Ante 1：只抽最低 Ante 1 的 Boss
        for _ in 0..20 {
            s.roll_upcoming_boss();
            assert!(s.upcoming_boss.unwrap().min_ante() <= 1);
        }
        // Ante 2：全部（最低 Ante ≤ 2）出現過一次之前不重複
        let mut s = EnvState::new(seed);
        s.ante = Ante::Two;
        s.boss_appearances = [0; crate::game::BOSS_BLIND_COUNT]; // 建立狀態時已抽過 Ante 1 的 Boss
        let pool = BossBlind::regular_bosses().iter().filter(|b| b.min_ante() <= 2).count();
        let mut seen: Vec<BossBlind> = Vec::new();
        for _ in 0..pool {
            s.roll_upcoming_boss();
            let b = s.upcoming_boss.unwrap();
            assert!(!seen.contains(&b), "repeat before the pool was exhausted");
            seen.push(b);
        }
        // Ante 8：Showdown
        s.ante = Ante::Eight;
        s.roll_upcoming_boss();
        assert!(s.upcoming_boss.unwrap().is_showdown());
        // 無盡 Ante 16：Showdown；Ante 12：一般 Boss
        s.endless_mode = true;
        s.endless_ante = 8;
        s.roll_upcoming_boss();
        assert!(s.upcoming_boss.unwrap().is_showdown());
        s.endless_ante = 4;
        s.roll_upcoming_boss();
        assert!(!s.upcoming_boss.unwrap().is_showdown());
    }
}

// ---------------------------------------------------------------- A: Stake / 貼紙

#[test]
fn a_stake_effects_stack() {
    for s in Stake::all() {
        let i = s.to_index();
        assert_eq!(s.discard_modifier(), if i >= Stake::Blue.to_index() { -1 } else { 0 }, "{s:?}");
        assert_eq!(s.hand_modifier(), 0, "{s:?}: no stake removes a hand");
        assert_eq!(s.hand_size_modifier(), 0, "{s:?}: no stake changes hand size");
        assert_eq!(s.booster_cost_modifier(), 0, "{s:?}: no stake changes pack prices");
        assert_eq!(s.has_eternal_jokers(), i >= Stake::Black.to_index());
        assert_eq!(s.has_perishable_jokers(), i >= Stake::Orange.to_index());
        assert_eq!(s.has_rental_jokers(), i >= Stake::Gold.to_index());
    }
}

/// 貼紙機率（遊戲 create_card）：一次擲骰 >0.7 Eternal、0.4–0.7 Perishable（互斥，且要相容），
/// 另擲 Rental >0.7（Rental 售價 $1）。比例以「相容的 Joker」為分母
#[test]
fn a_sticker_odds_gold_stake() {
    use crate::game::joker_rarity::{eternal_compat, perishable_compat};
    let mut s = EnvState::new_with_config(3, DeckType::Red, Stake::Gold);
    let (mut n, mut ne, mut np, mut e, mut p, mut r) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for _ in 0..8000 {
        s.jokers.clear(); // 不讓「已持有」影響商店抽樣
        s.refresh_shop();
        for it in s.shop.items.iter().filter(|it| it.is_joker()) {
            n += 1;
            let id = it.joker.id;
            assert!(!(it.joker.is_eternal && it.joker.is_perishable));
            if it.joker.is_eternal {
                assert!(eternal_compat(id).unwrap());
            }
            if it.joker.is_perishable {
                assert!(perishable_compat(id).unwrap());
            }
            ne += eternal_compat(id).unwrap() as usize;
            np += perishable_compat(id).unwrap() as usize;
            e += it.joker.is_eternal as usize;
            p += it.joker.is_perishable as usize;
            if it.joker.is_rental {
                r += 1;
                assert_eq!(it.cost, 1);
            }
        }
    }
    let share_e = e as f64 / ne as f64;
    let share_r = r as f64 / n as f64;
    assert!((share_e - 0.30).abs() < 0.015, "eternal {share_e}");
    assert!((share_r - 0.30).abs() < 0.015, "rental {share_r}");
    // Perishable：0.4–0.7 這段（30%），但 Eternal 不相容的 Joker 落在 >0.7 時也不會變 Perishable
    let share_p = p as f64 / np as f64;
    assert!((share_p - 0.30).abs() < 0.015, "perishable {share_p}");
    let mut w = EnvState::new_with_config(3, DeckType::Red, Stake::White);
    for _ in 0..200 {
        w.refresh_shop();
        assert!(w.shop.items.iter().all(|it| !it.joker.is_eternal && !it.joker.is_perishable && !it.joker.is_rental));
    }
}

/// 回合結束：Rental 每張 -$3（可變負數，不摧毀）；Perishable 5 回合後停用（不是摧毀）
#[test]
fn a_rental_and_perishable_at_round_end() {
    use crate::game::{JokerId, JokerSlot};
    let mut s = EnvState::new_with_config(4, DeckType::Red, Stake::Gold);
    s.money = 2;
    let mut rent = JokerSlot::new(JokerId::Joker);
    rent.is_rental = true;
    let mut per = JokerSlot::new(JokerId::GreedyJoker);
    per.is_perishable = true;
    per.perishable_rounds = 5;
    s.jokers = vec![rent.clone(), rent, per];
    for round in 1..=5 {
        s.end_of_round_stickers();
        assert_eq!(s.jokers.len(), 3, "nothing is destroyed");
        assert_eq!(s.jokers[2].debuffed, round == 5, "round {round}");
    }
    assert_eq!(s.money, 2 - 5 * 6);
    assert!(!s.jokers[2].is_active() && s.jokers[2].enabled);
}

// ---------------------------------------------------------------- A: 牌組

/// (deck, money, hands, discards, joker slots, hand size, consumable slots)
#[test]
fn a_deck_starting_values() {
    let table = [
        (DeckType::Red, 4, 4, 4, 5, 8, 2),
        (DeckType::Blue, 4, 5, 3, 5, 8, 2),
        (DeckType::Yellow, 14, 4, 3, 5, 8, 2),
        (DeckType::Green, 4, 4, 3, 5, 8, 2),
        (DeckType::Black, 4, 3, 3, 6, 8, 2),
        (DeckType::Magic, 4, 4, 3, 5, 8, 3), // Crystal Ball：+1 消耗品格（以前 reset 時容量還沒同步，測試記成 2）
        (DeckType::Nebula, 4, 4, 3, 5, 8, 1),
        (DeckType::Ghost, 4, 4, 3, 5, 8, 2),
        (DeckType::Abandoned, 4, 4, 3, 5, 8, 2),
        (DeckType::Checkered, 4, 4, 3, 5, 8, 2),
        (DeckType::Zodiac, 4, 4, 3, 5, 8, 2),
        (DeckType::Painted, 4, 4, 3, 4, 10, 2),
        (DeckType::Anaglyph, 4, 4, 3, 5, 8, 2),
        (DeckType::Plasma, 4, 4, 3, 5, 8, 2),
        (DeckType::Erratic, 4, 4, 3, 5, 8, 2),
    ];
    for (deck, money, hands, discards, jokers, hand_size, cons) in table {
        let cfg = crate::game::DeckConfig::from_deck_type(deck);
        let s = EnvState::new_with_config(1, deck, Stake::White);
        assert_eq!(s.money, money, "{deck:?} money");
        assert_eq!(cfg.plays_per_blind, hands, "{deck:?} hands");
        assert_eq!(cfg.discards_per_blind, discards, "{deck:?} discards");
        assert_eq!(cfg.joker_slots, jokers, "{deck:?} joker slots");
        assert_eq!(cfg.hand_size, hand_size, "{deck:?} hand size");
        assert_eq!(s.consumables.capacity, cons, "{deck:?} consumable slots");
    }
}

#[test]
fn a_deck_compositions() {
    let count = |deck: DeckType| -> Vec<Card> {
        let s = EnvState::new_with_config(5, deck, Stake::White);
        s.deck.iter().chain(s.hand.iter()).chain(s.discarded.iter()).copied().collect()
    };
    let red = count(DeckType::Red);
    assert_eq!(red.len(), 52);
    for suit in 0..4u8 {
        for rank in 1..=13u8 {
            assert_eq!(red.iter().filter(|c| c.rank == rank && c.suit == suit).count(), 1);
        }
    }
    let abandoned = count(DeckType::Abandoned);
    assert_eq!(abandoned.len(), 40);
    assert!(abandoned.iter().all(|c| c.rank <= 10));
    let checkered = count(DeckType::Checkered);
    assert_eq!(checkered.len(), 52);
    assert_eq!(checkered.iter().filter(|c| c.suit == 0).count(), 26); // 黑桃
    assert_eq!(checkered.iter().filter(|c| c.suit == 2).count(), 26); // 紅心
    let erratic = count(DeckType::Erratic);
    assert_eq!(erratic.len(), 52);
    assert!(erratic.iter().all(|c| (1..=13).contains(&c.rank) && c.suit < 4 && c.enhancement == Enhancement::None));
}

#[test]
fn a_deck_starting_items() {
    let magic = EnvState::new_with_config(1, DeckType::Magic, Stake::White);
    assert!(magic.voucher_effects.owned.contains(&VoucherId::CrystalBall));
    let fools = magic
        .consumables
        .items()
        .iter()
        .filter(|c| matches!(c, crate::game::Consumable::Tarot(TarotId::TheFool)))
        .count();
    assert_eq!(fools, 2);
    let nebula = EnvState::new_with_config(1, DeckType::Nebula, Stake::White);
    assert!(nebula.voucher_effects.owned.contains(&VoucherId::Telescope));
    let zodiac = EnvState::new_with_config(1, DeckType::Zodiac, Stake::White);
    for v in [VoucherId::Tarot_Merchant, VoucherId::Planet_Merchant, VoucherId::Overstock] {
        assert!(zodiac.voucher_effects.owned.contains(&v), "{v:?}");
    }
}

/// Green Deck：每剩餘出牌 +$2、每剩餘棄牌 +$1，沒有利息
#[test]
fn a_green_deck_round_money() {
    let mut g = EnvState::new_with_config(1, DeckType::Green, Stake::White);
    g.blind_type = Some(BlindType::Big);
    g.plays_left = 2;
    g.discards_left = 3;
    g.money = 50;
    g.jokers.clear();
    assert_eq!(g.calc_reward(), 4 + 2 * 2 + 3);
    let mut r = EnvState::new_with_config(1, DeckType::Red, Stake::White);
    r.blind_type = Some(BlindType::Big);
    r.plays_left = 2;
    r.discards_left = 3;
    r.money = 50;
    r.jokers.clear();
    assert_eq!(r.calc_reward(), 4 + 2 + 5); // $1/剩餘出牌，利息 $5（上限）
}

/// 進入 Blind：出牌 / 棄牌次數 = 牌組 + Stake（Blue 起 -1 棄牌）
#[test]
fn a_blind_start_hands_and_discards() {
    for (deck, stake, hands, discards) in [
        (DeckType::Red, Stake::White, 4, 4),
        (DeckType::Red, Stake::Blue, 4, 3),
        (DeckType::Red, Stake::Gold, 4, 3),
        (DeckType::Blue, Stake::Gold, 5, 2),
        (DeckType::Black, Stake::White, 3, 3),
    ] {
        let mut s = EnvState::new_with_config(2, deck, stake);
        crate::service::execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!((s.plays_left, s.discards_left), (hands, discards), "{deck:?} {stake:?}");
    }
    let _ = rand::rngs::StdRng::seed_from_u64(0).gen::<u8>();
}

#[test]
fn b_win_after_ante_8() {
    let mut s = EnvState::new(1);
    s.ante = Ante::Seven;
    assert!(s.advance_ante()); // 7 → 8
    assert_eq!(s.ante, Ante::Eight);
    assert!(!s.advance_ante()); // 打過 Ante 8 → 勝利
}

#[test]
fn a_anaglyph_double_tag_after_boss() {
    use crate::game::{Stage, TagId, ACTION_TYPE_NEXT_ROUND};
    use crate::service::execute_step_logic;
    // 打過 Boss 後得到一個 Double Tag；打過 Small / Big 則沒有
    for (blind, expect) in [(BlindType::Small, 0), (BlindType::Big, 0), (BlindType::Boss, 1)] {
        let mut s = EnvState::new_with_config(5, DeckType::Anaglyph, Stake::White);
        s.tags.clear();
        s.stage = Stage::Shop;
        s.blind_type = Some(blind);
        execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
        let n = s.tags.iter().filter(|t| t.id == TagId::DoubleTag).count();
        assert_eq!(n, expect, "{:?}", blind);
    }
    // 其他牌組打過 Boss 不給 Tag
    let mut s = EnvState::new_with_config(5, DeckType::Red, Stake::White);
    s.tags.clear();
    s.stage = Stage::Shop;
    s.blind_type = Some(BlindType::Boss);
    execute_step_logic(&mut s, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert!(s.tags.is_empty());
}

#[test]
fn a_plasma_deck_balances_chips_and_mult() {
    use crate::game::HandLevels;
    use crate::service::calculate_play_score;
    // 一對 A（無 Joker）：chips 10 + 11 + 11 = 32, mult 2
    // 一般：32 × 2 = 64；Plasma：(32 + 2) / 2 = 17 → 17 × 17 = 289
    let cards = vec![Card::new(1, 0), Card::new(1, 1)];
    let levels = HandLevels::new();
    let score = |plasma: bool| {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        calculate_play_score(&cards, &[], None, 3, 0, 0, 5, 0, true, false, 0, &levels, plasma, 1.0, 0, &mut rng).score
    };
    assert_eq!(score(false), 64);
    assert_eq!(score(true), 289);
    // 奇數和向下取整：Pair of 2s → chips 10+2+2=14, mult 2 → 16/2=8 → 64
    let twos = vec![Card::new(2, 0), Card::new(2, 1)];
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let r = calculate_play_score(&twos, &[], None, 3, 0, 0, 5, 0, true, false, 0, &levels, true, 1.0, 0, &mut rng);
    assert_eq!(r.score, 64);
}

#[test]
fn a_pack_rental_sells_for_one_and_debuffed_jokers_still_count_as_owned() {
    use crate::game::{JokerId, JokerSlot};
    // Gold Stake 卡包 Joker 擲到 Rental 時，售價是 $1
    let mut s = EnvState::new_with_config(3, DeckType::Red, Stake::Gold);
    let mut seen = false;
    for _ in 0..400 {
        let mut j = JokerSlot::new(JokerId::Joker);
        s.roll_pack_joker_stickers(&mut j);
        if j.is_rental {
            assert_eq!(j.sell_value, 1);
            seen = true;
        }
    }
    assert!(seen);
    // 過期 Perishable（debuffed）仍算持有：Temperance 會計入它的售價
    let mut s = EnvState::new(4);
    s.jokers.clear();
    let mut a = JokerSlot::new(JokerId::Joker);
    a.sell_value = 4;
    a.debuffed = true;
    s.jokers.push(a);
    s.consumables.clear();
    s.consumables.add(crate::game::Consumable::Tarot(TarotId::Temperance));
    s.stage = crate::game::Stage::Shop;
    let before = s.money;
    crate::service::execute_step_logic(&mut s, crate::game::ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert_eq!(s.money - before, 4);
}

#[test]
fn a_round_end_abilities_run_before_perishable_expiry() {
    use crate::game::{JokerId, JokerSlot};
    // 遊戲：每張 Joker 先做回合結束能力，再算 Perishable。最後一輪的 Popcorn 會先吃完消失，不會被留下來變成 debuff
    let mut s = EnvState::new_with_config(9, DeckType::Red, Stake::Orange);
    s.jokers.clear();
    let mut p = JokerSlot::new(JokerId::Popcorn);
    p.ab.mult = 4.0;
    p.is_perishable = true;
    p.perishable_rounds = 1;
    s.jokers.push(p);
    crate::service::step::end_of_round_jokers(&mut s);
    assert!(s.jokers.is_empty());
}
