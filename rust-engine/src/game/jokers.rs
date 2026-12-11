//! Joker 的數值狀態與卡牌判定小工具（稽核 E/F）。
//!
//! 行為依 Balatro 1.0.1o（遊戲的 calculate_joker），以自己的話重寫；計分流程在 service::pipeline。
//! 數值一律用 f64（遊戲是 Lua 的 double），避免 f32 累積誤差（例如 Vampire 的 ×1.1）。

use super::cards::{Card, Enhancement};
use super::joker::JokerId;

/// 遊戲 ability 表裡會變動的數值
#[derive(Clone, Debug, PartialEq)]
pub struct Ability {
    /// ability.mult：Ceremonial Dagger、Spare Trousers、Ride the Bus、Flash Card、Popcorn、Green Joker、Red Card
    pub mult: f64,
    /// ability.x_mult：Hologram、Vampire、Constellation、Obelisk、Lucky Cat、Glass Joker、Campfire、Madness、
    /// Hit the Road、Ramen、Yorick、Canio
    pub x_mult: f64,
    /// extra.chips：Runner、Square Joker、Ice Cream、Wee Joker、Castle
    pub chips: f64,
    /// 計數器：Seltzer 剩餘次數、Invisible Joker 經過回合、Yorick 剩餘棄牌、Rocket 的錢、Turtle Bean 手牌、
    /// Loyalty Card 建立時的出牌數、To Do List 的目標牌型
    pub n: i64,
    /// 已做過「建立時」的設定（To Do List 抽牌型、Loyalty Card 記下當時的出牌數）
    pub ready: bool,
}

impl Ability {
    pub fn initial(id: JokerId) -> Self {
        let mut a = Ability { mult: 0.0, x_mult: 1.0, chips: 0.0, n: 0, ready: false };
        match id {
            JokerId::Popcorn => a.mult = 20.0,
            JokerId::Joker => a.mult = 4.0,
            JokerId::Ramen => a.x_mult = 2.0,
            JokerId::IceCream => a.chips = 100.0,
            JokerId::Selzer => a.n = 10,
            JokerId::Yorick => a.n = 23,
            JokerId::Rocket => a.n = 1,
            JokerId::TurtleBean => a.n = 5,
            JokerId::ToDoList => a.n = 0, // High Card
            _ => {}
        }
        a
    }
}

/// 遊戲的點數 id（A = 14）；Stone 沒有點數
pub fn id(c: &Card) -> Option<u8> {
    super::poker::game_id(c)
}

/// 遊戲的 nominal（計分 chips 的點數部分）：2..10, J/Q/K = 10, A = 11
pub fn nominal(c: &Card) -> f64 {
    match c.rank {
        1 => 11.0,
        11..=13 => 10.0,
        r => r as f64,
    }
}

/// 遊戲的 is_face()：被 debuff 的牌不算；Pareidolia 時每張牌都算；Stone 沒有點數所以不算（除非 Pareidolia）
pub fn is_face(c: &Card, pareidolia: bool) -> bool {
    if c.debuffed {
        return false;
    }
    pareidolia || matches!(id(c), Some(11..=13))
}

/// 遊戲的 is_suit()（一般用途，不是同花判定）：被 debuff 的牌不算任何花色；Stone 沒有花色；Wild 算所有花色；
/// Smeared 讓紅心/方塊、黑桃/梅花互通
pub fn is_suit(c: &Card, suit: u8, smeared: bool) -> bool {
    if c.debuffed || c.enhancement == Enhancement::Stone {
        return false;
    }
    if c.enhancement == Enhancement::Wild {
        return true;
    }
    if smeared && ((c.suit == 1 || c.suit == 2) == (suit == 1 || suit == 2)) {
        return true;
    }
    c.suit == suit
}

/// 同上，但不看 debuff（遊戲 is_suit 的 bypass_debuff，Flower Pot / Seeing Double 的第一輪用）
pub fn is_suit_bypass(c: &Card, suit: u8, smeared: bool) -> bool {
    let mut x = *c;
    x.debuffed = false;
    is_suit(&x, suit, smeared)
}

/// Blueprint 能不能複製（遊戲 P_CENTERS 的 blueprint_compat）
pub fn blueprint_compat(id: JokerId) -> bool {
    super::joker_rarity::blueprint_compat(id).unwrap_or(false)
}
