//! 牌型判定（稽核 D）。行為依 Balatro 1.0.1o 的牌型判定，以自己的話重寫：
//!
//! * 同點數組：只認「剛好 N 張」同點數的組（四條不會同時被當成對子組）；Stone 牌沒有點數。
//! * 同花：打出 5 張（Four Fingers 時 4 張以上）且最多 5 張時，依 黑桃 → 紅心 → 梅花 → 方塊 的順序找第一個
//!   張數足夠的花色。Wild（沒被 debuff 時）算所有花色；Smeared 讓紅心/方塊、黑桃/梅花互通；Stone 不算任何花色；
//!   被 debuff 的一般牌仍以原本花色計算。
//! * 順子：點數 2..A，A 可當 1 或 14；Four Fingers 只要 4 連；Shortcut 可以跳過一個空的點數（不能從 A 往上接 2）。
//! * 同花順 = 同時有同花與順子（四指時兩組不一定是同一批牌），計分牌為兩組的聯集。
//! * 「包含」的牌型：葫蘆含三條、兩對、對子；四條含三條；三條含對子；五條含四條……（遊戲的 poker_hands 表）。
//! * High Card 計分的是「最高」那張：點數、人頭牌（J<Q<K<A）、花色（方塊<梅花<紅心<黑桃）依序比較；Stone 最低。
//! * Royal Flush 只是 Straight Flush 的顯示名稱，不是獨立牌型（HandId::RoyalFlush 不會被產生）。

use super::cards::{Card, Enhancement};
use super::hand_types::HandId;

/// 影響牌型判定的 Joker
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PokerRules {
    pub four_fingers: bool,
    pub shortcut: bool,
    pub smeared: bool,
}

/// 依遊戲順序（最好的在前）
pub const GAME_HANDS: [HandId; 12] = [
    HandId::FlushFive,
    HandId::FlushHouse,
    HandId::FiveKind,
    HandId::StraightFlush,
    HandId::FourKind,
    HandId::FullHouse,
    HandId::Flush,
    HandId::Straight,
    HandId::ThreeKind,
    HandId::TwoPair,
    HandId::Pair,
    HandId::HighCard,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PokerResult {
    /// 打出的牌型
    pub hand: HandId,
    /// 這手牌「包含」的牌型（以 HandId::to_index 為索引；RoyalFlush 永遠 false）
    pub contains: [bool; 13],
    /// 組成牌型的牌（輸入順序的索引，由左到右）。計分時另外加入 Stone 牌，Splash 讓全部計分（見計分流程）
    pub scoring: Vec<usize>,
}

impl PokerResult {
    pub fn has(&self, h: HandId) -> bool {
        self.contains[h.to_index()]
    }
}

/// 遊戲的點數 id：2..10, J=11, Q=12, K=13, A=14；Stone 沒有點數
pub fn game_id(c: &Card) -> Option<u8> {
    if c.enhancement == Enhancement::Stone {
        None
    } else if c.rank == 1 {
        Some(14)
    } else {
        Some(c.rank)
    }
}

/// 牌型判定用的「是不是這個花色」（遊戲 is_suit 的 flush 版本）
pub fn is_suit_for_flush(c: &Card, suit: u8, smeared: bool) -> bool {
    if c.enhancement == Enhancement::Stone {
        return false;
    }
    if c.enhancement == Enhancement::Wild && !c.debuffed {
        return true;
    }
    if smeared && is_red(c.suit) == is_red(suit) {
        return true;
    }
    c.suit == suit
}

fn is_red(s: u8) -> bool {
    s == 1 || s == 2
}

/// 剛好 n 張同點數的組，依點數由高到低
fn x_same(cards: &[Card], n: usize) -> Vec<Vec<usize>> {
    let mut groups: Vec<(u8, Vec<usize>)> = Vec::new();
    for id in (2..=14u8).rev() {
        let g: Vec<usize> = (0..cards.len()).filter(|&i| game_id(&cards[i]) == Some(id)).collect();
        if g.len() == n {
            groups.push((id, g));
        }
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

fn flush(cards: &[Card], r: &PokerRules) -> Option<Vec<usize>> {
    let need = if r.four_fingers { 4 } else { 5 };
    if cards.len() > 5 || cards.len() < need {
        return None;
    }
    // 遊戲的檢查順序：黑桃、紅心、梅花、方塊（引擎花色 0 = 黑桃、1 = 方塊、2 = 紅心、3 = 梅花）
    for suit in [0u8, 2, 3, 1] {
        let t: Vec<usize> = (0..cards.len()).filter(|&i| is_suit_for_flush(&cards[i], suit, r.smeared)).collect();
        if t.len() >= need {
            return Some(t);
        }
    }
    None
}

fn straight(cards: &[Card], r: &PokerRules) -> Option<Vec<usize>> {
    let need = if r.four_fingers { 4 } else { 5 };
    if cards.len() > 5 || cards.len() < need {
        return None;
    }
    let by_id = |id: u8| -> Vec<usize> { (0..cards.len()).filter(|&i| game_id(&cards[i]) == Some(id)).collect() };
    let mut t: Vec<usize> = Vec::new();
    let mut len = 0;
    let mut found = false;
    let mut skipped = false;
    for j in 1..=14u8 {
        let id = if j == 1 { 14 } else { j };
        let here = by_id(id);
        if !here.is_empty() {
            len += 1;
            skipped = false;
            t.extend(here);
        } else if r.shortcut && !skipped && j != 14 {
            skipped = true;
        } else {
            len = 0;
            skipped = false;
            if found {
                break;
            }
            t.clear();
        }
        if len >= need {
            found = true;
        }
    }
    if found {
        Some(t)
    } else {
        None
    }
}

/// 遊戲 get_nominal 的排序鍵：點數 → 人頭牌 → 花色；Stone 一律最低
fn high_key(c: &Card) -> (i32, i32, i32) {
    let nominal = match c.rank {
        1 => 11,
        11..=13 => 10,
        r => r as i32,
    };
    let face = match c.rank {
        11 => 1,
        12 => 2,
        13 => 3,
        1 => 4,
        _ => 0,
    };
    // 花色權重：方塊 1 < 梅花 2 < 紅心 3 < 黑桃 4
    let suit = match c.suit {
        1 => 1,
        3 => 2,
        2 => 3,
        _ => 4,
    };
    if c.enhancement == Enhancement::Stone {
        (nominal - 100_000, face, -suit)
    } else {
        (nominal, face, suit)
    }
}

pub fn evaluate(cards: &[Card], r: &PokerRules) -> PokerResult {
    let mut contains = [false; 13];
    if cards.is_empty() {
        return PokerResult { hand: HandId::HighCard, contains, scoring: Vec::new() };
    }
    let p5 = x_same(cards, 5);
    let p4 = x_same(cards, 4);
    let p3 = x_same(cards, 3);
    let p2 = x_same(cards, 2);
    let fl = flush(cards, r);
    let st = straight(cards, r);
    let mut best: Option<(HandId, Vec<usize>)> = None;
    let mut set = |h: HandId, cards_of: Vec<usize>, best: &mut Option<(HandId, Vec<usize>)>| {
        contains[h.to_index()] = true;
        if best.is_none() {
            *best = Some((h, cards_of));
        }
    };
    let full_house = |p3: &Vec<Vec<usize>>, p2: &Vec<Vec<usize>>| {
        let mut v = p3[0].clone();
        v.extend(p2[0].iter().copied());
        v
    };

    if !p5.is_empty() && fl.is_some() {
        set(HandId::FlushFive, p5[0].clone(), &mut best);
    }
    if !p3.is_empty() && !p2.is_empty() && fl.is_some() {
        set(HandId::FlushHouse, full_house(&p3, &p2), &mut best);
    }
    if !p5.is_empty() {
        set(HandId::FiveKind, p5[0].clone(), &mut best);
    }
    if let (Some(f), Some(s)) = (&fl, &st) {
        let mut v = f.clone();
        for &i in s {
            if !v.contains(&i) {
                v.push(i);
            }
        }
        set(HandId::StraightFlush, v, &mut best);
    }
    if !p4.is_empty() {
        set(HandId::FourKind, p4[0].clone(), &mut best);
    }
    if !p3.is_empty() && !p2.is_empty() {
        set(HandId::FullHouse, full_house(&p3, &p2), &mut best);
    }
    if let Some(f) = &fl {
        set(HandId::Flush, f.clone(), &mut best);
    }
    if let Some(s) = &st {
        set(HandId::Straight, s.clone(), &mut best);
    }
    if !p3.is_empty() {
        set(HandId::ThreeKind, p3[0].clone(), &mut best);
    }
    if p2.len() == 2 || (p3.len() == 1 && p2.len() == 1) {
        let mut v = p2[0].clone();
        v.extend(if p2.len() == 2 { p2[1].clone() } else { p3[0].clone() });
        set(HandId::TwoPair, v, &mut best);
    }
    if !p2.is_empty() {
        set(HandId::Pair, p2[0].clone(), &mut best);
    }
    let hi = (0..cards.len()).max_by_key(|&i| (high_key(&cards[i]), std::cmp::Reverse(i))).unwrap();
    set(HandId::HighCard, vec![hi], &mut best);
    // 五條也算四條、四條也算三條、三條也算對子
    if contains[HandId::FiveKind.to_index()] {
        contains[HandId::FourKind.to_index()] = true;
    }
    if contains[HandId::FourKind.to_index()] {
        contains[HandId::ThreeKind.to_index()] = true;
    }
    if contains[HandId::ThreeKind.to_index()] {
        contains[HandId::Pair.to_index()] = true;
    }

    let (hand, mut scoring) = best.unwrap();
    scoring.sort_unstable();
    PokerResult { hand, contains, scoring }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(r: u8, s: u8) -> Card {
        Card::new(r, s)
    }

    #[test]
    fn basic_hands_and_scoring_cards() {
        let r = PokerRules::default();
        let pair = evaluate(&[c(13, 0), c(13, 1), c(5, 2)], &r);
        assert_eq!(pair.hand, HandId::Pair);
        assert_eq!(pair.scoring, vec![0, 1]);
        let fh = evaluate(&[c(13, 0), c(13, 1), c(13, 2), c(5, 0), c(5, 1)], &r);
        assert_eq!(fh.hand, HandId::FullHouse);
        assert!(fh.has(HandId::TwoPair) && fh.has(HandId::ThreeKind) && fh.has(HandId::Pair));
        let wheel = evaluate(&[c(1, 0), c(2, 0), c(3, 0), c(4, 0), c(5, 0)], &r);
        assert_eq!(wheel.hand, HandId::StraightFlush);
        let royal = evaluate(&[c(10, 0), c(11, 0), c(12, 0), c(13, 0), c(1, 0)], &r);
        assert_eq!(royal.hand, HandId::StraightFlush);
        let wrap = evaluate(&[c(12, 0), c(13, 1), c(1, 2), c(2, 3), c(3, 0)], &r);
        assert_eq!(wrap.hand, HandId::HighCard);
        assert_eq!(wrap.scoring, vec![2]);
    }

    #[test]
    fn four_fingers_and_shortcut() {
        let ff = PokerRules { four_fingers: true, ..Default::default() };
        assert_eq!(evaluate(&[c(2, 0), c(3, 1), c(4, 2), c(5, 3)], &ff).hand, HandId::Straight);
        assert_eq!(evaluate(&[c(2, 0), c(9, 0), c(4, 0), c(13, 0)], &ff).hand, HandId::Flush);
        let sc = PokerRules { shortcut: true, ..Default::default() };
        assert_eq!(evaluate(&[c(2, 0), c(4, 1), c(6, 2), c(8, 3), c(10, 0)], &sc).hand, HandId::Straight);
    }
}

/// 遊戲的牌型名稱
pub fn hand_from_game_name(name: &str) -> Option<HandId> {
    Some(match name {
        "High Card" => HandId::HighCard,
        "Pair" => HandId::Pair,
        "Two Pair" => HandId::TwoPair,
        "Three of a Kind" => HandId::ThreeKind,
        "Straight" => HandId::Straight,
        "Flush" => HandId::Flush,
        "Full House" => HandId::FullHouse,
        "Four of a Kind" => HandId::FourKind,
        "Straight Flush" => HandId::StraightFlush,
        "Five of a Kind" => HandId::FiveKind,
        "Flush House" => HandId::FlushHouse,
        "Flush Five" => HandId::FlushFive,
        _ => return None,
    })
}

#[cfg(test)]
pub(crate) mod golden {
    use super::*;
    use crate::game::cards::{Edition, Seal};
    use serde_json::Value;

    /// golden JSON 的一張牌（scripts/oracle 的格式）
    pub fn card_from_json(v: &Value) -> Card {
        let mut c = Card::new(v["r"].as_u64().unwrap() as u8, v["s"].as_u64().unwrap() as u8);
        c.enhancement = match v["enh"].as_str() {
            Some("bonus") => Enhancement::Bonus,
            Some("mult") => Enhancement::Mult,
            Some("wild") => Enhancement::Wild,
            Some("glass") => Enhancement::Glass,
            Some("steel") => Enhancement::Steel,
            Some("stone") => Enhancement::Stone,
            Some("gold") => Enhancement::Gold,
            Some("lucky") => Enhancement::Lucky,
            _ => Enhancement::None,
        };
        c.edition = match v["ed"].as_str() {
            Some("foil") => Edition::Foil,
            Some("holo") => Edition::Holographic,
            Some("polychrome") => Edition::Polychrome,
            _ => Edition::Base,
        };
        c.seal = match v["seal"].as_str() {
            Some("Gold") => Seal::Gold,
            Some("Red") => Seal::Red,
            Some("Blue") => Seal::Blue,
            Some("Purple") => Seal::Purple,
            _ => Seal::None,
        };
        c.bonus_chips = v["perma"].as_i64().unwrap_or(0);
        c.debuffed = v["debuff"].as_bool().unwrap_or(false);
        c
    }

    #[test]
    fn d_poker_hands_match_the_game() {
        let data: Value = serde_json::from_str(include_str!("../../golden/poker.json")).unwrap();
        let cases = data["cases"].as_array().unwrap();
        assert!(cases.len() >= 1000);
        let mut bad = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let cards: Vec<Card> = case["cards"].as_array().unwrap().iter().map(card_from_json).collect();
            let jk: Vec<&str> = case["jokers"].as_array().unwrap().iter().map(|j| j.as_str().unwrap()).collect();
            let rules = PokerRules {
                four_fingers: jk.contains(&"j_four_fingers"),
                shortcut: jk.contains(&"j_shortcut"),
                smeared: jk.contains(&"j_smeared"),
            };
            let got = evaluate(&cards, &rules);
            let want_hand = hand_from_game_name(case["hand"].as_str().unwrap()).unwrap();
            let want_scoring: Vec<usize> =
                case["scoring"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let mut want_contains = [false; 13];
            for h in case["contains"].as_array().unwrap() {
                want_contains[hand_from_game_name(h.as_str().unwrap()).unwrap().to_index()] = true;
            }
            if got.hand != want_hand || got.scoring != want_scoring || got.contains != want_contains {
                bad.push(format!("#{i} {case}\n  got {:?} {:?}", got.hand, got.scoring));
            }
        }
        assert!(bad.is_empty(), "{} mismatches, first:\n{}", bad.len(), bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
    }
}

#[cfg(test)]
mod agree_with_fast_classifier {
    use super::*;
    use crate::game::scoring::{classify_hand, JokerRules};
    use proptest::prelude::*;

    fn card() -> impl Strategy<Value = Card> {
        (1u8..=13, 0u8..4, 0u8..12, any::<bool>()).prop_map(|(r, s, e, d)| {
            let mut c = Card::new(r, s);
            c.enhancement = match e {
                0 => Enhancement::Wild,
                1 => Enhancement::Stone,
                _ => Enhancement::None,
            };
            c.debuffed = d && e < 3;
            c
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 20000, .. ProptestConfig::default() })]
        /// 觀測與獎勵用的快速牌型判定（scoring::classify_hand）必須與照遊戲寫的 poker::evaluate 相同
        #[test]
        fn fast_classifier_matches_game_rules(hand in prop::collection::vec(card(), 1..=5), ff: bool, sc: bool, sm: bool) {
            let rules = JokerRules { four_fingers: ff, shortcut: sc, smeared: sm, ..Default::default() };
            let pr = PokerRules { four_fingers: ff, shortcut: sc, smeared: sm };
            let fast = classify_hand(&hand, &rules);
            let game = evaluate(&hand, &pr).hand;
            let fast = if fast == HandId::RoyalFlush { HandId::StraightFlush } else { fast };
            prop_assert_eq!(fast, game, "{:?}", hand);
        }
    }
}
