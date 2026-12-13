//! 計分引擎
//!
//! 處理牌型判定和基礎計分邏輯

use super::cards::{Card, Enhancement};
use super::constants::MAX_SELECTED;
use super::hand_types::{HandId, HandScore};
use super::joker::JokerId;

// ============================================================================
// Joker Rules - 規則修改類 Joker 的效果
// ============================================================================

/// Joker 規則修改
///
/// 用於傳遞規則修改類 Joker 的效果到牌型判定邏輯：
/// - FourFingers (#126): 順子/同花只需 4 張牌
/// - Shortcut (#127): 順子可跳過 1 個點數
/// - Splash (#128): 所有牌計入所有牌型（所有牌計分）
/// - Pareidolia (#172): 所有牌視為人頭牌
/// - Smeared (#129): 紅黑花色合併（Hearts=Diamonds, Spades=Clubs）
/// - OopsAll6s (#253): 所有 6 算作每種花色
#[derive(Clone, Debug, Default)]
pub struct JokerRules {
    /// FourFingers (#126): 順子/同花只需 4 張牌
    pub four_fingers: bool,
    /// Shortcut (#127): 順子可跳過 1 個點數
    pub shortcut: bool,
    /// Splash (#128): 所有牌計入所有牌型
    pub splash: bool,
    /// Pareidolia (#172): 所有牌視為人頭牌
    pub pareidolia: bool,
    /// Smeared (#129): 紅黑花色合併
    pub smeared: bool,
    /// OopsAll6s (#253): 所有 6 算作每種花色
    pub oops_all_6s: bool,
}

impl JokerRules {
    pub fn new() -> Self {
        Self::default()
    }

    /// 從 Joker 列表構建規則
    pub fn from_jokers(jokers: &[super::joker::JokerSlot]) -> Self {
        let mut rules = Self::new();
        for joker in jokers.iter().filter(|j| j.is_active()) {
            match joker.id {
                JokerId::FourFingers => rules.four_fingers = true,
                JokerId::Shortcut => rules.shortcut = true,
                JokerId::Splash => rules.splash = true,
                JokerId::Pareidolia => rules.pareidolia = true,
                JokerId::Smeared => rules.smeared = true,
                // （Oops! All 6s 在遊戲裡是把機率加倍，不影響牌型；舊版的「6 當 Wild」是自創的）
                _ => {}
            }
        }
        rules
    }

    /// 獲取順子/同花所需的最少張數
    pub fn min_cards_for_straight_flush(&self) -> usize {
        if self.four_fingers {
            4
        } else {
            5
        }
    }
}

/// 判定手牌的牌型並計算基礎分數
pub fn score_hand(hand: &[Card]) -> HandScore {
    score_hand_with_rules(hand, &JokerRules::default())
}

/// 判定手牌的牌型（考慮 Joker 規則修改）
pub fn score_hand_with_rules(hand: &[Card], rules: &JokerRules) -> HandScore {
    HandScore::new(classify_hand(hand, rules))
}

/// 牌型判定（零配置版本）：只看前 MAX_SELECTED 張中計入牌型的牌（非 Stone、非面朝下）。
///
/// 判定順序（強→弱）：FlushFive > FlushHouse > FiveKind > Royal/StraightFlush > FourKind
/// > FullHouse > Flush > Straight > ThreeKind > TwoPair > Pair > HighCard。
/// 修正前 FiveKind / FlushHouse / FlushFive 永遠不會出現（五張同點被判成 HighCard 或 Flush，
/// Flush House 被判成 FullHouse）。等價性由 `reference_classify` 性質測試保證。
pub fn classify_hand(hand: &[Card], rules: &JokerRules) -> HandId {
    let mut feats = [CardFeat::INACTIVE; MAX_SELECTED];
    let mut n = 0;
    for card in hand.iter().take(MAX_SELECTED) {
        feats[n] = CardFeat::new(card, rules);
        n += 1;
    }
    classify_feats(&feats[..n], rules)
}

/// 牌型判定只需要的單張特徵（預先算好，讓 best_hand_type 的 56 種組合不必重複解析 Card）
#[derive(Clone, Copy)]
pub(crate) struct CardFeat {
    active: bool, // counts_for_hand（面朝下的牌照常算；debuff 的牌也照常組成牌型）
    rank: u8,     // 0..=12
    wild: bool,   // Wild 強化，或 OopsAll6s 下的 6
    suit: u8,     // 有效花色（Smeared 合併後）
}

impl CardFeat {
    pub(crate) const INACTIVE: CardFeat = CardFeat { active: false, rank: 0, wild: false, suit: 0 };

    #[inline]
    pub(crate) fn new(card: &Card, rules: &JokerRules) -> Self {
        if !card.counts_for_hand() {
            return Self::INACTIVE;
        }
        // 遊戲：被 debuff 的 Wild 在同花判定時不算萬用
        let wild = card.enhancement == Enhancement::Wild && !card.debuffed;
        let suit = if rules.smeared {
            match card.suit {
                1 | 2 => 1,
                0 | 3 => 0,
                s => s,
            }
        } else {
            card.suit
        };
        CardFeat { active: true, rank: card.rank - 1, wild, suit }
    }
}

#[inline]
pub(crate) fn classify_feats_pub(feats: &[CardFeat], rules: &JokerRules) -> HandId {
    classify_feats(feats, rules)
}

#[inline]
fn classify_feats(feats: &[CardFeat], rules: &JokerRules) -> HandId {
    // 分支極少的統計（≤5 張）：點數計數用 13 個 4-bit 計數器打包在 u64，花色用 4 個 4-bit 計數器打包在 u16
    let mut cnt = 0u64;
    let mut suits = 0u16;
    let mut rank_mask = 0u16;
    let mut wild_count = 0u8;
    let mut active = 0u8;
    for f in feats {
        let a = f.active as u8;
        active += a;
        rank_mask |= (a as u16) << f.rank;
        cnt += (a as u64) << (4 * f.rank as u32);
        wild_count += a & f.wild as u8;
        suits += ((a & !f.wild as u8) as u16) << (4 * f.suit as u32);
    }
    if active == 0 {
        return HandId::HighCard;
    }
    let mut c1 = 0u8;
    for f in feats {
        let c = ((cnt >> (4 * f.rank as u32)) & 0xF) as u8 * f.active as u8;
        c1 = c1.max(c);
    }
    // 次大的同點數量：其餘 active-c1 張分在 distinct-1 個點數上，每個至少 1 張；
    // 因為總張數 ≤ 5 且 c1 是最大值，分佈唯一 ⇒ 次大 = 剩餘張數 − (其餘點數個數 − 1)
    let distinct = rank_mask.count_ones() as u8;
    let c2 = if distinct >= 2 { (active - c1) - (distinct - 2) } else { 0 };
    let max_suit = ((suits & 0xF).max((suits >> 4) & 0xF).max((suits >> 8) & 0xF).max(suits >> 12)) as u8;
    let is_flush = max_suit + wild_count >= rules.min_cards_for_straight_flush() as u8;
    let is_straight = straight_from_mask(rank_mask, rules);
    if c1 >= 5 {
        return if is_flush { HandId::FlushFive } else { HandId::FiveKind };
    }
    if c1 == 3 && c2 == 2 && is_flush {
        return HandId::FlushHouse;
    }
    if is_flush && is_straight {
        // Royal Flush 在遊戲裡只是 Straight Flush 的顯示名稱
        return HandId::StraightFlush;
    }
    if c1 == 4 {
        return HandId::FourKind;
    }
    if c1 == 3 && c2 == 2 {
        return HandId::FullHouse;
    }
    if is_flush {
        return HandId::Flush;
    }
    if is_straight {
        return HandId::Straight;
    }
    match (c1, c2) {
        (3, _) => HandId::ThreeKind,
        (2, 2) => HandId::TwoPair,
        (2, _) => HandId::Pair,
        _ => HandId::HighCard,
    }
}

/// 順子判定（13-bit rank 遮罩，bit 0 = A … bit 12 = K），照遊戲的 get_straight 寫：
/// 從 A(低) 走到 A(高)，連續出現的點數累計長度；Shortcut 可以跳過一個空的點數（不能接在 A(高) 之後）
pub fn straight_from_mask(m: u16, rules: &JokerRules) -> bool {
    let need = rules.min_cards_for_straight_flush() as u32;
    let has = |j: u32| -> bool {
        // j = 1..=14：1 與 14 都是 A（bit 0），其餘是 bit j-1
        if j == 1 || j == 14 {
            m & 1 != 0
        } else {
            m & (1 << (j - 1)) != 0
        }
    };
    let mut len = 0;
    let mut skipped = false;
    for j in 1..=14u32 {
        if has(j) {
            len += 1;
            skipped = false;
        } else if rules.shortcut && !skipped && j != 14 {
            skipped = true;
        } else {
            len = 0;
            skipped = false;
        }
        if len >= need {
            return true;
        }
    }
    false
}

/// 參考實作（修正牌型後的直譯版本），僅供性質測試對拍
#[cfg(test)]
pub fn reference_classify(hand: &[Card], rules: &JokerRules) -> HandId {
    // 參考實作：照遊戲寫的 poker::evaluate（Royal Flush 不是獨立牌型）
    let pr = super::poker::PokerRules { four_fingers: rules.four_fingers, shortcut: rules.shortcut, smeared: rules.smeared };
    let n = hand.len().min(MAX_SELECTED);
    super::poker::evaluate(&hand[..n], &pr).hand
}

/// 檢查是否為順子
pub fn check_straight(rank_counts: &[u8; 13]) -> bool {
    check_straight_with_rules(rank_counts, &JokerRules::default())
}

/// 檢查是否為順子（考慮 Joker 規則）
///
/// - FourFingers: 只需 4 張連續牌
/// - Shortcut: 可跳過 1 個點數
pub fn check_straight_with_rules(rank_counts: &[u8; 13], rules: &JokerRules) -> bool {
    let min_cards = rules.min_cards_for_straight_flush();

    if rules.shortcut {
        // Shortcut: 允許跳過 1 個點數
        // 使用滑動窗口，允許最多 1 個 gap
        check_straight_with_gap(rank_counts, min_cards, 1)
    } else {
        // 標準順子檢查
        check_straight_normal(rank_counts, min_cards)
    }
}

/// 標準順子檢查
fn check_straight_normal(rank_counts: &[u8; 13], min_cards: usize) -> bool {
    // 檢查連續牌
    let mut consecutive = 0;
    for count in rank_counts.iter() {
        if *count > 0 {
            consecutive += 1;
            if consecutive >= min_cards {
                return true;
            }
        } else {
            consecutive = 0;
        }
    }

    // 檢查 A-low straights (wheel variants)
    // For 5-card: A-2-3-4-5
    // For 4-card: A-2-3-4
    if rank_counts[0] > 0 {
        // Ace
        let low_cards: Vec<bool> = (1..=4).map(|i| rank_counts[i] > 0).collect();
        let count = low_cards.iter().filter(|&&x| x).count() + 1; // +1 for Ace
        if count >= min_cards {
            return true;
        }
    }

    // 檢查 A-high straights (broadway variants)
    // For 5-card: 10-J-Q-K-A
    // For 4-card: J-Q-K-A or 10-J-Q-K-A with 4 required
    if rank_counts[0] > 0 {
        // Ace
        let high_cards: Vec<bool> = (9..=12).map(|i| rank_counts[i] > 0).collect();
        let count = high_cards.iter().filter(|&&x| x).count() + 1; // +1 for Ace
        if count >= min_cards {
            return true;
        }
    }

    false
}

/// 允許 gap 的順子檢查（Shortcut Joker）
fn check_straight_with_gap(rank_counts: &[u8; 13], min_cards: usize, max_gaps: usize) -> bool {
    // 使用窗口滑動檢查
    // 對於 5 張順子允許 1 gap，窗口大小為 6（5 張 + 1 gap）
    // 對於 4 張順子允許 1 gap，窗口大小為 5（4 張 + 1 gap）
    let window_size = min_cards + max_gaps;

    // 檢查主要範圍（2-K，索引 1-12）
    for start in 0..=(13 - window_size) {
        let cards_in_window: usize = rank_counts[start..start + window_size]
            .iter()
            .filter(|&&c| c > 0)
            .count();
        let gaps = window_size - cards_in_window;
        if cards_in_window >= min_cards && gaps <= max_gaps {
            return true;
        }
    }

    // 檢查 Ace-low straights with gap
    // A-2-3-4-5 範圍，允許 1 gap
    if rank_counts[0] > 0 {
        // Ace
        let low_range: Vec<bool> = (1..1 + window_size - 1)
            .filter(|&i| i < 13)
            .map(|i| rank_counts[i] > 0)
            .collect();
        let cards = low_range.iter().filter(|&&x| x).count() + 1; // +1 for Ace
        if cards >= min_cards {
            return true;
        }
    }

    // 檢查 Ace-high straights with gap
    // 10-J-Q-K-A 範圍，允許 1 gap
    if rank_counts[0] > 0 {
        // Ace
        let high_start = 13 - window_size;
        let high_range: Vec<bool> = (high_start..13)
            .filter(|&i| i > 0)
            .map(|i| rank_counts[i] > 0)
            .collect();
        let cards = high_range.iter().filter(|&&x| x).count() + 1; // +1 for Ace
        if cards >= min_cards {
            return true;
        }
    }

    false
}

/// 檢查是否為皇家同花順的點數組合
/// A, 10, J, Q, K（bit 0, 9..=12）
const ROYAL_MASK: u16 = 1 | (0b1111 << 9);

pub fn is_royal(rank_counts: &[u8; 13]) -> bool {
    rank_counts[0] > 0      // A
        && rank_counts[9] > 0   // 10
        && rank_counts[10] > 0  // J
        && rank_counts[11] > 0  // Q
        && rank_counts[12] > 0 // K
}

/// 計算手牌潛力分數（用於 observation）
pub fn hand_potential(hand: &[Card]) -> f32 {
    let score = score_hand(hand);
    let raw_score = score.raw_score();
    (raw_score as f32 / 200.0).min(1.0)
}

// ============================================================================
// 單元測試
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::cards::Card;

    fn make_cards(ranks_suits: &[(u8, u8)]) -> Vec<Card> {
        ranks_suits.iter().map(|&(r, s)| Card::new(r, s)).collect()
    }

    #[test]
    fn test_high_card() {
        let cards = make_cards(&[(2, 0), (4, 1), (6, 2), (8, 3), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);
        assert_eq!(score.base_chips, 5);
        assert_eq!(score.base_mult, 1);
    }

    #[test]
    fn test_pair() {
        let cards = make_cards(&[(2, 0), (2, 1), (6, 2), (8, 3), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Pair);
        assert_eq!(score.base_chips, 10);
        assert_eq!(score.base_mult, 2);
    }

    #[test]
    fn test_two_pair() {
        let cards = make_cards(&[(2, 0), (2, 1), (8, 2), (8, 3), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::TwoPair);
        assert_eq!(score.base_chips, 20);
        assert_eq!(score.base_mult, 2);
    }

    #[test]
    fn test_three_of_a_kind() {
        let cards = make_cards(&[(5, 0), (5, 1), (5, 2), (8, 3), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::ThreeKind);
        assert_eq!(score.base_chips, 30);
        assert_eq!(score.base_mult, 3);
    }

    #[test]
    fn test_straight() {
        let cards = make_cards(&[(5, 0), (6, 1), (7, 2), (8, 3), (9, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Straight);
        assert_eq!(score.base_chips, 30);
        assert_eq!(score.base_mult, 4);
    }

    #[test]
    fn test_straight_wheel() {
        // A-2-3-4-5
        let cards = make_cards(&[(1, 0), (2, 1), (3, 2), (4, 3), (5, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_straight_broadway() {
        // 10-J-Q-K-A
        let cards = make_cards(&[(10, 0), (11, 1), (12, 2), (13, 3), (1, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_flush() {
        let cards = make_cards(&[(2, 0), (4, 0), (6, 0), (8, 0), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Flush);
        assert_eq!(score.base_chips, 35);
        assert_eq!(score.base_mult, 4);
    }

    #[test]
    fn test_full_house() {
        let cards = make_cards(&[(5, 0), (5, 1), (5, 2), (8, 0), (8, 1)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::FullHouse);
        assert_eq!(score.base_chips, 40);
        assert_eq!(score.base_mult, 4);
    }

    #[test]
    fn test_four_of_a_kind() {
        let cards = make_cards(&[(7, 0), (7, 1), (7, 2), (7, 3), (10, 0)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::FourKind);
        assert_eq!(score.base_chips, 60);
        assert_eq!(score.base_mult, 7);
    }

    #[test]
    fn test_straight_flush() {
        let cards = make_cards(&[(5, 2), (6, 2), (7, 2), (8, 2), (9, 2)]);
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::StraightFlush);
        assert_eq!(score.base_chips, 100);
        assert_eq!(score.base_mult, 8);
    }

    #[test]
    fn test_royal_flush() {
        let cards = make_cards(&[(10, 3), (11, 3), (12, 3), (13, 3), (1, 3)]);
        let score = score_hand(&cards);
        // 遊戲：Royal Flush 只是 Straight Flush 的顯示名稱
        assert_eq!(score.id, HandId::StraightFlush);
        assert_eq!(score.base_chips, 100);
        assert_eq!(score.base_mult, 8);
    }

    #[test]
    fn test_empty_hand() {
        let cards: Vec<Card> = vec![];
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);
    }

    #[test]
    fn test_wild_card_flush() {
        // 4 hearts + 1 wild = flush
        let mut cards = make_cards(&[(2, 2), (4, 2), (6, 2), (8, 2), (10, 0)]);
        cards[4].enhancement = Enhancement::Wild;
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Flush);
    }

    #[test]
    fn test_stone_card_excluded() {
        // Stone 牌不參與牌型判定
        let mut cards = make_cards(&[(5, 0), (5, 1), (5, 2), (8, 3), (10, 0)]);
        // 如果 Stone 牌也算，這會是三條，但 Stone 不算
        cards[2].enhancement = Enhancement::Stone;
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Pair); // 只剩兩張 5
    }

    #[test]
    fn test_hand_potential() {
        let cards = make_cards(&[(5, 0), (5, 1), (5, 2), (8, 3), (10, 0)]);
        let potential = hand_potential(&cards);
        // Three of a kind: 30 * 3 = 90, 90/200 = 0.45
        assert!((potential - 0.45).abs() < 0.01);
    }

    // ========================================================================
    // JokerRules 測試 - FourFingers (#126)
    // ========================================================================

    #[test]
    fn test_four_fingers_flush_with_4_cards() {
        // 4 張同花 - 正常情況不是 Flush，但 FourFingers 啟用時是
        let cards = make_cards(&[(2, 2), (4, 2), (6, 2), (8, 2)]);

        // 無 FourFingers
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 FourFingers
        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Flush);
    }

    #[test]
    fn test_four_fingers_straight_with_4_cards() {
        // 4 張順子 - 正常情況不是 Straight，但 FourFingers 啟用時是
        let cards = make_cards(&[(5, 0), (6, 1), (7, 2), (8, 3)]);

        // 無 FourFingers
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 FourFingers
        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_four_fingers_straight_flush_with_4_cards() {
        // 4 張同花順 - FourFingers 啟用時應識別
        let cards = make_cards(&[(5, 2), (6, 2), (7, 2), (8, 2)]);

        // 無 FourFingers
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 FourFingers
        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::StraightFlush);
    }

    #[test]
    fn test_four_fingers_wheel_straight() {
        // A-2-3-4 (4-card wheel straight)
        let cards = make_cards(&[(1, 0), (2, 1), (3, 2), (4, 3)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_four_fingers_broadway_straight() {
        // J-Q-K-A (4-card broadway)
        let cards = make_cards(&[(11, 0), (12, 1), (13, 2), (1, 3)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_four_fingers_still_requires_4_cards() {
        // Only 3 cards - not enough for FourFingers flush
        let cards = make_cards(&[(2, 2), (4, 2), (6, 2)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::HighCard);
    }

    // ========================================================================
    // JokerRules 測試 - Shortcut (#127)
    // ========================================================================

    #[test]
    fn test_shortcut_straight_with_gap() {
        // 有間隔的順子：2-3-5-6-7（跳過 4）
        let cards = make_cards(&[(2, 0), (3, 1), (5, 2), (6, 3), (7, 0)]);

        // 無 Shortcut
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 Shortcut
        let mut rules = JokerRules::new();
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_shortcut_with_two_gaps_fails() {
        // 遊戲：Shortcut 允許多個「單一」空格（不能連續兩個），2-3-5-7-8 是順子
        let cards = make_cards(&[(2, 0), (3, 1), (5, 2), (7, 3), (8, 0)]);

        let mut rules = JokerRules::new();
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_shortcut_wheel_with_gap() {
        // A-2-4-5-6 (wheel with gap at 3)
        let cards = make_cards(&[(1, 0), (2, 1), (4, 2), (5, 3), (6, 0)]);

        let mut rules = JokerRules::new();
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    #[test]
    fn test_shortcut_gap_at_end() {
        // 3-4-5-6-8 (gap at 7)
        let cards = make_cards(&[(3, 0), (4, 1), (5, 2), (6, 3), (8, 0)]);

        let mut rules = JokerRules::new();
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight);
    }

    // ========================================================================
    // JokerRules 測試 - Smeared (#129)
    // ========================================================================

    #[test]
    fn test_smeared_suit_merging() {
        // 3 Hearts + 2 Diamonds - 正常情況不是 Flush
        // Smeared: Hearts 和 Diamonds 視為同色
        let cards = make_cards(&[(2, 2), (4, 2), (6, 2), (8, 1), (10, 1)]);

        // 無 Smeared
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 Smeared
        let mut rules = JokerRules::new();
        rules.smeared = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Flush);
    }

    #[test]
    fn test_smeared_black_suits() {
        // 3 Spades + 2 Clubs - Smeared 應視為同色
        let cards = make_cards(&[(2, 0), (4, 0), (6, 0), (8, 3), (10, 3)]);

        // 無 Smeared
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::HighCard);

        // 有 Smeared
        let mut rules = JokerRules::new();
        rules.smeared = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Flush);
    }

    #[test]
    fn test_smeared_mixed_red_black() {
        // 3 red (2H, 4H, 6D) + 2 black (8S, 10C) - NOT a flush even with Smeared
        let cards = make_cards(&[(2, 2), (4, 2), (6, 1), (8, 0), (10, 3)]);

        let mut rules = JokerRules::new();
        rules.smeared = true;
        let score = score_hand_with_rules(&cards, &rules);
        // 3 red cards, 2 black cards - neither group has 5
        assert_eq!(score.id, HandId::HighCard);
    }

    #[test]
    fn test_smeared_straight_flush() {
        // 5-6-7-8-9 with 3 Hearts + 2 Diamonds - Smeared makes it a Straight Flush
        let cards = make_cards(&[(5, 2), (6, 2), (7, 2), (8, 1), (9, 1)]);

        // Without Smeared - only Straight
        let score = score_hand(&cards);
        assert_eq!(score.id, HandId::Straight);

        // With Smeared - becomes Straight Flush
        let mut rules = JokerRules::new();
        rules.smeared = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::StraightFlush);
    }

    // ========================================================================
    // JokerRules 測試 - Combined Rules
    // ========================================================================

    #[test]
    fn test_four_fingers_and_shortcut_combined() {
        // 4 張帶間隔順子：3-4-6-7（跳過 5）
        let cards = make_cards(&[(3, 0), (4, 1), (6, 2), (7, 3)]);

        // 只有 FourFingers
        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::HighCard); // 有間隔，不是順子

        // FourFingers + Shortcut
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Straight); // 4 張允許 1 gap
    }

    #[test]
    fn test_smeared_four_fingers_combo() {
        // 4 cards: 3 Hearts + 1 Diamond - with FourFingers + Smeared = Flush
        let cards = make_cards(&[(2, 2), (4, 2), (6, 2), (8, 1)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        rules.smeared = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::Flush);
    }

    #[test]
    fn test_all_three_straight_rules() {
        // 3 cards consecutive + 1 gap, same "smeared" suit
        // 4-5-6-8 all red (2 Hearts, 2 Diamonds)
        let cards = make_cards(&[(4, 2), (5, 2), (6, 1), (8, 1)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        rules.shortcut = true;
        rules.smeared = true;

        let score = score_hand_with_rules(&cards, &rules);
        // 4 cards, 1 gap allowed, all same "red" suit = Straight Flush
        assert_eq!(score.id, HandId::StraightFlush);
    }

    #[test]
    fn test_shortcut_four_fingers_straight_flush() {
        // 4 cards with gap, same suit: 5-6-8-9 all Hearts
        let cards = make_cards(&[(5, 2), (6, 2), (8, 2), (9, 2)]);

        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        rules.shortcut = true;
        let score = score_hand_with_rules(&cards, &rules);
        assert_eq!(score.id, HandId::StraightFlush);
    }

    // ========================================================================
    // JokerRules 結構測試
    // ========================================================================

    #[test]
    fn test_joker_rules_from_jokers() {
        use crate::game::JokerSlot;

        // Create jokers with rule-modifying effects
        let jokers = vec![
            JokerSlot::new(JokerId::FourFingers),
            JokerSlot::new(JokerId::Shortcut),
            JokerSlot::new(JokerId::Splash),
            JokerSlot::new(JokerId::Pareidolia),
            JokerSlot::new(JokerId::Smeared),
        ];

        let rules = JokerRules::from_jokers(&jokers);

        assert!(rules.four_fingers);
        assert!(rules.shortcut);
        assert!(rules.splash);
        assert!(rules.pareidolia);
        assert!(rules.smeared);
    }

    #[test]
    fn test_joker_rules_disabled_jokers_ignored() {
        use crate::game::JokerSlot;

        // Create disabled jokers
        let mut joker = JokerSlot::new(JokerId::FourFingers);
        joker.enabled = false;

        let jokers = vec![joker];
        let rules = JokerRules::from_jokers(&jokers);

        // Disabled Joker should not activate the rule
        assert!(!rules.four_fingers);
    }

    #[test]
    fn test_min_cards_for_straight_flush() {
        // Default rules - need 5 cards
        let rules = JokerRules::new();
        assert_eq!(rules.min_cards_for_straight_flush(), 5);

        // With FourFingers - need only 4 cards
        let mut rules = JokerRules::new();
        rules.four_fingers = true;
        assert_eq!(rules.min_cards_for_straight_flush(), 4);
    }
}

/// 整手最佳牌型：在所有 ≤ MAX_SELECTED 張的子集中取最強者。
///
/// 因為 `classify_hand` 對「加入更多牌」是單調的（性質測試 `best_hand_*` 驗證），只需列舉
/// 大小恰為 min(n, 5) 的子集：8 張手牌從 218 個子集降到 56 個，且全程無 heap 配置。
/// 剪枝：整手都湊不出同花、也湊不出順子時，任何 ≤5 張子集都不可能是同花／順子類牌型
/// （子集的花色計數與點數遮罩都 ≤ 整手，而同花／順子判定對兩者單調），
/// 最佳牌型只由整手的點數計數決定，且所需張數都 ≤ 5。否則回傳 None，交給完整列舉。
/// 正確性由 `best_hand_equals_brute_force*` 對拍直譯參考實作保證。
fn best_hand_without_flush_or_straight(feats: &[CardFeat], rules: &JokerRules) -> Option<HandId> {
    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    let mut wild = 0u8;
    let mut rank_mask = 0u16;
    for f in feats.iter().filter(|f| f.active) {
        rank_counts[f.rank as usize] += 1;
        rank_mask |= 1 << f.rank;
        if f.wild {
            wild += 1;
        } else {
            suit_counts[f.suit as usize] += 1;
        }
    }
    let max_suit = *suit_counts.iter().max().unwrap();
    if max_suit + wild >= rules.min_cards_for_straight_flush() as u8 || straight_from_mask(rank_mask, rules) {
        return None;
    }
    let (mut c1, mut c2) = (0u8, 0u8);
    for &c in &rank_counts {
        if c > c1 {
            c2 = c1;
            c1 = c;
        } else if c > c2 {
            c2 = c;
        }
    }
    Some(match (c1, c2) {
        (c, _) if c >= 5 => HandId::FiveKind,
        (4, _) => HandId::FourKind,
        (3, c) if c >= 2 => HandId::FullHouse,
        (3, _) => HandId::ThreeKind,
        (2, 2) => HandId::TwoPair,
        (2, _) => HandId::Pair,
        _ => HandId::HighCard,
    })
}

/// Gosper's hack：下一個位元數相同的遮罩（數值遞增）。`|` 換成 `^` 是等價異變：兩邊的位元不重疊
#[inline]
fn next_k_subset(mask: u32) -> u32 {
    let c = mask & mask.wrapping_neg();
    let r = mask + c;
    (((r ^ mask) >> 2) / c) | r
}

/// 整手「看得到的牌」能組出的最佳牌型（觀測用，所以面朝下的牌不算，避免洩漏看不到的資訊）
pub fn best_hand_type(hand: &[Card], rules: &JokerRules) -> HandId {
    let n = hand.len().min(super::constants::HAND_SIZE);
    if n == 0 {
        return HandId::HighCard;
    }
    let k = n.min(MAX_SELECTED) as u32;
    let mut feats = [CardFeat::INACTIVE; 32];
    for (f, c) in feats.iter_mut().zip(&hand[..n]) {
        *f = if c.face_down { CardFeat::INACTIVE } else { CardFeat::new(c, rules) };
    }
    if let Some(id) = best_hand_without_flush_or_straight(&feats[..n], rules) {
        return id;
    }
    let mut best = HandId::HighCard;
    let mut buf = [CardFeat::INACTIVE; MAX_SELECTED];
    // Gosper's hack：只列舉恰好 k 個位元的遮罩（與原本「全部遮罩再篩 count_ones」順序相同）
    let mut mask: u32 = (1u32 << k) - 1;
    let limit = 1u32 << n;
    while mask < limit {
        let mut len = 0;
        let mut bits = mask;
        while bits != 0 {
            buf[len] = feats[bits.trailing_zeros() as usize];
            len += 1;
            bits &= bits - 1;
        }
        let id = classify_feats(&buf[..len], rules);
        if id.to_index() > best.to_index() {
            best = id;
            if best == HandId::FlushFive {
                break;
            }
        }
        mask = next_k_subset(mask);
    }
    best
}

/// 觀測輔助（0.4）：整手「看得到的牌」中最佳牌型的計分牌，bit i 對應 hand[i]。
///
/// 列舉大小恰為 min(看得到的牌數, 5) 的子集，取牌型最強者；牌型相同時取點數總和最大的子集
/// （例如三個對子時選點數最高的兩對、同花時選點數最高的五張）。再用遊戲的 `poker::evaluate`
/// 找出這五張中真正計分的牌（例如 Pair 只有那兩張）。面朝下與 Stone 的牌不算，不洩漏看不到的資訊。
pub fn best_hand_scoring_mask(hand: &[Card], rules: &JokerRules) -> u16 {
    let n = hand.len().min(super::constants::HAND_SIZE);
    let mut feats = [CardFeat::INACTIVE; 32];
    let mut value = [0u8; 32];
    let mut idx = [0usize; 32]; // 看得到的牌 → 手牌位置
    let mut m = 0;
    for (i, c) in hand[..n].iter().enumerate() {
        if c.face_down || !c.counts_for_hand() {
            continue;
        }
        feats[m] = CardFeat::new(c, rules);
        value[m] = super::poker::game_id(c).unwrap_or(0);
        idx[m] = i;
        m += 1;
    }
    if m == 0 {
        return 0;
    }
    if let Some(id) = best_hand_without_flush_or_straight(&feats[..m], rules) {
        return rank_hand_mask(id, &feats[..m], &value[..m], &idx[..m]);
    }
    enumerated_scoring_mask(hand, rules, &feats[..m], &value[..m], &idx[..m])
}

/// 整手湊不出同花 / 順子時（常見情況），最佳牌型只看點數：直接挑點數最高的組合，不必列舉子集。
/// 與列舉版的「牌型相同取點數總和最大」一致（例如三個對子取最高的兩對）。
fn rank_hand_mask(id: HandId, feats: &[CardFeat], value: &[u8], idx: &[usize]) -> u16 {
    let mut cnt = [0u8; 13];
    let mut val = [0u8; 13]; // 點數 → 遊戲點數（A = 14）
    for (f, &v) in feats.iter().zip(value) {
        cnt[f.rank as usize] += 1;
        val[f.rank as usize] = v;
    }
    // 點數由高到低
    let mut order: [usize; 13] = core::array::from_fn(|r| r);
    order.sort_unstable_by(|&a, &b| val[b].cmp(&val[a]).then(b.cmp(&a)));
    let pick = |need: u8, skip: Option<usize>| order.iter().copied().find(|&r| cnt[r] >= need && Some(r) != skip);
    let mut want = [0u8; 13]; // 每個點數要幾張
    match id {
        HandId::HighCard => {
            if let Some(r) = pick(1, None) {
                want[r] = 1;
            }
        }
        HandId::Pair | HandId::ThreeKind | HandId::FourKind | HandId::FiveKind => {
            let need = match id {
                HandId::Pair => 2,
                HandId::ThreeKind => 3,
                HandId::FourKind => 4,
                _ => 5,
            };
            if let Some(r) = pick(need, None) {
                want[r] = need;
            }
        }
        HandId::TwoPair | HandId::FullHouse => {
            let first = if id == HandId::FullHouse { 3 } else { 2 };
            if let Some(a) = pick(first, None) {
                want[a] = first;
                if let Some(b) = pick(2, Some(a)) {
                    want[b] = 2;
                }
            }
        }
        _ => {}
    }
    let mut mask = 0u16;
    for (f, &i) in feats.iter().zip(idx) {
        let r = f.rank as usize;
        if want[r] > 0 {
            want[r] -= 1;
            mask |= 1 << i;
        }
    }
    mask
}

/// 列舉版（同花 / 順子可能出現時用；性質測試也拿它對拍 `rank_hand_mask`）
fn enumerated_scoring_mask(hand: &[Card], rules: &JokerRules, feats: &[CardFeat], value: &[u8], idx: &[usize]) -> u16 {
    let m = feats.len();
    let k = m.min(MAX_SELECTED) as u32;
    let mut buf = [CardFeat::INACTIVE; MAX_SELECTED];
    let (mut best_id, mut best_sum, mut best_mask) = (0usize, 0u32, 0u32);
    let mut mask: u32 = (1u32 << k) - 1;
    let limit = 1u32 << m;
    while mask < limit {
        let (mut len, mut sum, mut bits) = (0, 0u32, mask);
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            buf[len] = feats[j];
            sum += value[j] as u32;
            len += 1;
            bits &= bits - 1;
        }
        let id = classify_feats(&buf[..len], rules).to_index();
        if best_mask == 0 || id > best_id || (id == best_id && sum > best_sum) {
            (best_id, best_sum, best_mask) = (id, sum, mask);
        }
        mask = next_k_subset(mask);
    }
    let mut chosen = [hand[0]; MAX_SELECTED];
    let mut pos = [0usize; MAX_SELECTED];
    let (mut len, mut bits) = (0, best_mask);
    while bits != 0 {
        let j = bits.trailing_zeros() as usize;
        chosen[len] = hand[idx[j]];
        pos[len] = idx[j];
        len += 1;
        bits &= bits - 1;
    }
    // 這條路徑只在整手可能湊出同花 / 順子時走到；FourFingers、Shortcut 會讓五張中有不計分的牌，照遊戲的 evaluate 判斷。
    // 各計分牌位置不同，所以 `|` 換成 `^` 是等價異變
    let pr = super::poker::PokerRules { four_fingers: rules.four_fingers, shortcut: rules.shortcut, smeared: rules.smeared };
    super::poker::evaluate(&chosen[..len], &pr).scoring.iter().fold(0u16, |acc, &s| acc | (1 << pos[s]))
}


#[cfg(test)]
mod classify_props {
    use super::*;
    use crate::game::cards::{Edition, Seal};
    use proptest::prelude::*;

    fn card() -> impl Strategy<Value = Card> {
        (1u8..=13, 0u8..4, 0u8..9, any::<bool>()).prop_map(|(rank, suit, e, fd)| {
            let enhancement = match e {
                0 => Enhancement::Wild,
                1 => Enhancement::Stone,
                2 => Enhancement::Glass,
                _ => Enhancement::None,
            };
            { let mut c = Card::new(rank, suit); c.enhancement = enhancement; c.face_down = fd && e == 3; c }
        })
    }

    /// 刻意製造重複點數 / 花色，讓 Five of a Kind、Flush House 等高階牌型常常出現
    fn dense_card() -> impl Strategy<Value = Card> {
        (prop_oneof![Just(1u8), Just(10), Just(11), Just(12), Just(13), 2u8..=9], 0u8..2, 0u8..12)
            .prop_map(|(rank, suit, e)| {
                let mut c = Card::new(rank, suit);
                c.enhancement = if e == 0 { Enhancement::Wild } else { Enhancement::None };
                c
            })
    }

    fn rules() -> impl Strategy<Value = JokerRules> {
        (any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>()).prop_map(|(f, s, sm, o)| JokerRules {
            four_fingers: f,
            shortcut: s,
            smeared: sm,
            oops_all_6s: o,
            ..Default::default()
        })
    }

    fn brute_force_best(hand: &[Card], r: &JokerRules) -> usize {
        let n = hand.len();
        let mut best = 0;
        for mask in 1u32..(1u32 << n) {
            if mask.count_ones() as usize > MAX_SELECTED {
                continue;
            }
            // best_hand_type 只看看得到的牌
            if (0..n).any(|i| mask >> i & 1 == 1 && hand[i].face_down) {
                continue;
            }
            let sub: Vec<Card> = (0..n).filter(|i| mask >> i & 1 == 1).map(|i| hand[i]).collect();
            best = best.max(reference_classify(&sub, r).to_index());
        }
        best
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 20000, .. ProptestConfig::default() })]

        /// 零配置位元版本與直譯參考實作逐一相同
        #[test]
        fn classify_matches_reference(hand in prop::collection::vec(card(), 0..=5), r in rules()) {
            prop_assert_eq!(classify_hand(&hand, &r), reference_classify(&hand, &r));
        }

        #[test]
        fn classify_matches_reference_dense(hand in prop::collection::vec(dense_card(), 1..=5), r in rules()) {
            prop_assert_eq!(classify_hand(&hand, &r), reference_classify(&hand, &r));
        }

        /// 單調性 ⇒ 只列舉 min(n,5) 張子集即可：與暴力列舉所有 ≤5 張子集結果相同
        #[test]
        fn best_hand_equals_brute_force(hand in prop::collection::vec(card(), 1..=8), r in rules()) {
            prop_assert_eq!(best_hand_type(&hand, &r).to_index(), brute_force_best(&hand, &r));
        }

        /// 0.4 觀測輔助：計分牌只來自看得到的牌，最多 5 張，而且打出它們正好得到整手的最佳牌型
        #[test]
        fn scoring_mask_plays_the_best_hand(hand in prop::collection::vec(card(), 1..=12), r in rules()) {
            let mask = best_hand_scoring_mask(&hand, &r);
            let visible = hand.iter().enumerate().filter(|(_, c)| !c.face_down && c.counts_for_hand()).fold(0u16, |a, (i, _)| a | 1 << i);
            prop_assert_eq!(mask & !visible, 0);
            prop_assert!(mask.count_ones() as usize <= MAX_SELECTED);
            prop_assert_eq!(mask == 0, visible == 0);
            let played: Vec<Card> = (0..hand.len()).filter(|i| mask >> i & 1 == 1).map(|i| hand[i]).collect();
            if !played.is_empty() {
                prop_assert_eq!(classify_hand(&played, &r), best_hand_type(&hand, &r));
            }
        }

        /// 只看點數的快速路徑與列舉版選出同一組牌
        #[test]
        fn rank_fast_path_matches_enumeration(hand in prop::collection::vec(card(), 1..=12), r in rules()) {
            let n = hand.len();
            let (mut feats, mut value, mut idx) = (Vec::new(), Vec::new(), Vec::new());
            for (i, c) in hand.iter().enumerate() {
                if !c.face_down && c.counts_for_hand() {
                    feats.push(CardFeat::new(c, &r));
                    value.push(super::super::poker::game_id(c).unwrap_or(0));
                    idx.push(i);
                }
            }
            prop_assume!(!feats.is_empty() && n > 0);
            if let Some(id) = best_hand_without_flush_or_straight(&feats, &r) {
                prop_assert_eq!(rank_hand_mask(id, &feats, &value, &idx), enumerated_scoring_mask(&hand, &r, &feats, &value, &idx));
            }
        }

        #[test]
        fn scoring_mask_plays_the_best_hand_dense(hand in prop::collection::vec(dense_card(), 1..=12), r in rules()) {
            let mask = best_hand_scoring_mask(&hand, &r);
            let played: Vec<Card> = (0..hand.len()).filter(|i| mask >> i & 1 == 1).map(|i| hand[i]).collect();
            prop_assert_eq!(classify_hand(&played, &r), best_hand_type(&hand, &r));
        }

        #[test]
        fn best_hand_equals_brute_force_dense(hand in prop::collection::vec(dense_card(), 1..=8), r in rules()) {
            prop_assert_eq!(best_hand_type(&hand, &r).to_index(), brute_force_best(&hand, &r));
        }
    }

    /// 規格：三個原本無法達成的牌型
    #[test]
    fn five_kind_flush_house_flush_five_are_reachable() {
        let c = |rank, suit| Card::new(rank, suit);
        let r = JokerRules::default();
        assert_eq!(classify_hand(&[c(13, 0), c(13, 1), c(13, 2), c(13, 3), c(13, 0)], &r), HandId::FiveKind);
        assert_eq!(classify_hand(&[c(13, 2); 5], &r), HandId::FlushFive);
        assert_eq!(classify_hand(&[c(13, 2), c(13, 2), c(13, 2), c(4, 2), c(4, 2)], &r), HandId::FlushHouse);
        assert_eq!(classify_hand(&[c(13, 2), c(13, 0), c(13, 2), c(4, 2), c(4, 2)], &r), HandId::FullHouse);
        assert_eq!(classify_hand(&[c(1, 2), c(10, 2), c(11, 2), c(12, 2), c(13, 2)], &r), HandId::StraightFlush);
    }
}
