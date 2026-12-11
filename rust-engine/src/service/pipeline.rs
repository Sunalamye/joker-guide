//! 出牌計分流程（稽核 E），順序依 Balatro 1.0.1o 的 evaluate_play，以自己的話重寫：
//!
//! 1. 判定牌型與計分牌（Splash：全部計分；否則另外加入 Stone 牌），牌型的出牌次數 +1。
//! 2. Boss 的 debuff_hand（被擋下：chips = mult = 0，只有 Matador 的「被擋」效果）。
//! 3. Joker「出牌前」效果（Space Joker 升級、Runner、Green Joker…），之後才讀牌型等級的基礎 chips / mult。
//! 4. The Flint 減半基礎值。
//! 5. 計分牌由左到右：被 debuff 的牌只標記 Boss 觸發；其他牌依「Red Seal + Joker 重觸發」次數，每次：
//!    牌本身（chips → mult → 金錢 → Glass ×Mult → 版本 Foil/Holo/Poly），再每張 Joker 的單牌效果。
//! 6. 留在手上的牌由左到右：Steel ×1.5、Baron、Shoot the Moon、Raised Fist、Reserved Parking；
//!    有效果時 Red Seal / Mime 重觸發。
//! 7. Joker 由左到右：版本 chips/mult → 主效果（+mult → +chips → ×mult）→ 其他 Joker 對它的效果（Baseball Card）
//!    → 版本 ×mult（Polychrome）；接著消耗品（Observatory 的星球牌）。
//! 8. 牌組的最後一步（Plasma Deck 平衡）。
//! 9. 摧毀計分牌（Sixth Sense、Glass 1/4）；Glass Joker / Canio 對被摧毀的牌反應。
//! 10. 分數 = ⌊chips × mult⌋。之後所有 Joker 的「出牌後」效果（Ice Cream、Seltzer）。
//!
//! 數值全部 f64，與遊戲相同。

use rand::Rng;

use crate::game::cards::{Card, Edition, Enhancement, Seal};
use crate::game::consumables::{Consumable, PlanetId, SpectralId, TarotId};
use crate::game::hand_types::HandId;
use crate::game::joker::JokerId;
use crate::game::jokers::{id, is_face, is_suit, is_suit_bypass, nominal};
use crate::game::poker::{evaluate, PokerResult, PokerRules};
use crate::game::BossBlind;

use super::joker_events;
use super::state::EnvState;

/// 這一手打出的牌
#[derive(Clone, Debug)]
pub struct Play {
    /// 打出的牌（由左到右）。Hiker、Midas Mask、Vampire 會直接改這些牌
    pub cards: Vec<Card>,
    /// 計分牌（cards 的索引，由左到右）
    pub scoring: Vec<usize>,
    pub hand: HandId,
    pub poker: PokerResult,
    /// 這一次重觸發中 Lucky 牌有觸發（Lucky Cat 用）
    lucky_trigger: bool,
    /// 遊戲每幀更新的計數（Steel / Stone Joker、Driver's License、Swashbuckler）：計分是一次跑完的，
    /// 所以用的是出牌前的值（Vampire / Midas Mask 在這手改的強化不算）
    steel_tally: usize,
    stone_tally: usize,
    driver_tally: usize,
    swash: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayOutcome {
    pub hand: HandId,
    pub chips: f64,
    pub mult: f64,
    pub score: f64,
    /// 被擋下（Psychic / Eye / Mouth）
    pub blocked: bool,
    /// 被摧毀的打出牌（cards 的索引）
    pub destroyed: Vec<usize>,
    /// 計分中 Lucky 牌觸發次數（舊介面）
    pub lucky_triggers: i32,
    /// Joker 加的 chips、加的 mult、乘上的 ×mult（獎勵函數的「Joker 貢獻」資訊用，不影響計分）
    pub joker_chips: f64,
    pub joker_mult: f64,
    pub joker_x: f64,
    /// 所有 +mult 的總和（含牌型基礎值）
    pub add_mult_total: f64,
}

impl Default for HandId {
    fn default() -> Self {
        HandId::HighCard
    }
}

/// Joker 對某個情境的回應（遊戲 calculate_joker 的回傳表）
#[derive(Clone, Copy, Debug, Default)]
struct Eff {
    chips: f64,
    mult: f64,
    /// 0 = 沒有 ×Mult
    x_mult: f64,
    dollars: i64,
    reps: u32,
    level_up: bool,
    /// 有回傳（即使是空表）——Mime / Red Seal 的「這張牌有效果」判斷用
    any: bool,
}

impl Eff {
    fn some() -> Option<Eff> {
        Some(Eff { any: true, ..Default::default() })
    }
    fn chips(c: f64) -> Option<Eff> {
        Some(Eff { chips: c, any: true, ..Default::default() })
    }
    fn mult(m: f64) -> Option<Eff> {
        Some(Eff { mult: m, any: true, ..Default::default() })
    }
    fn xmult(x: f64) -> Option<Eff> {
        Some(Eff { x_mult: x, any: true, ..Default::default() })
    }
    fn dollars(d: i64) -> Option<Eff> {
        Some(Eff { dollars: d, any: true, ..Default::default() })
    }
    fn reps(n: u32) -> Option<Eff> {
        Some(Eff { reps: n, any: true, ..Default::default() })
    }
}

#[derive(Clone, Copy, Debug)]
enum Ctx {
    Before,
    /// 計分牌（play.cards 的索引）
    Individual(usize),
    Repetition(usize),
    /// 手上的牌（state.hand 的索引）
    Held(usize),
    HeldRepetition(usize),
    Main,
    /// 主效果之後，對第 n 張 Joker 的「其他 Joker」效果
    OtherJoker(usize),
    After,
    Blocked,
    Destroying(usize),
}

fn has(st: &EnvState, j: JokerId) -> bool {
    st.jokers.iter().any(|x| x.is_active() && x.id == j)
}

fn room_for_consumable(st: &EnvState) -> bool {
    !st.consumables.is_full()
}

fn add_tarot(st: &mut EnvState) {
    if room_for_consumable(st) {
        let all = TarotId::all();
        let i = st.rng.gen_range(0..all.len());
        st.consumables.add(Consumable::Tarot(all[i]));
    }
}

fn add_spectral(st: &mut EnvState) {
    if room_for_consumable(st) {
        let all = SpectralId::all();
        let i = st.rng.gen_range(0..all.len());
        st.consumables.add(Consumable::Spectral(all[i]));
    }
}

/// 整副牌（牌庫 + 手上 + 棄牌堆 + 這手打出的）
fn full_deck<'a>(st: &'a EnvState, play: &'a Play) -> impl Iterator<Item = &'a Card> {
    st.deck.iter().chain(st.hand.iter()).chain(st.discarded.iter()).chain(play.cards.iter())
}

/// 遊戲 get_chip_bonus：Stone 50 + 永久加成；其他 = 點數 + Bonus 30 + 永久加成
fn card_chips(c: &Card) -> f64 {
    let perma = c.bonus_chips as f64;
    match c.enhancement {
        Enhancement::Stone => 50.0 + perma,
        Enhancement::Bonus => nominal(c) + 30.0 + perma,
        _ => nominal(c) + perma,
    }
}

/// 一張 Joker 對某情境的效果。Blueprint / Brainstorm 會轉去計算被複製的那張（`copy` > 0 時不改變 Joker 自己的數值）
fn calc(st: &mut EnvState, play: &mut Play, j: usize, ctx: Ctx, copy: usize) -> Option<Eff> {
    if !st.jokers[j].is_active() {
        return None;
    }
    let me = st.jokers[j].id;
    if me == JokerId::Blueprint || me == JokerId::Brainstorm {
        let target = if me == JokerId::Blueprint { j + 1 } else { 0 };
        if target < st.jokers.len() && target != j {
            if copy + 1 > st.jokers.len() + 1 {
                return None;
            }
            return calc(st, play, target, ctx, copy + 1);
        }
        return None;
    }
    let bp = copy > 0;
    let pare = has(st, JokerId::Pareidolia);
    let smeared = has(st, JokerId::Smeared);
    let prob = st.probability_normal();
    let hand = play.hand;
    match ctx {
        Ctx::Before => before(st, play, j, me, bp, pare, prob),
        Ctx::Individual(ci) => {
            let c = play.cards[ci];
            let cid = id(&c);
            match me {
                JokerId::Hiker => {
                    play.cards[ci].bonus_chips += 5;
                    Eff::some()
                }
                JokerId::Lucky_Cat if play.lucky_trigger && !bp => {
                    st.jokers[j].ab.x_mult += 0.25;
                    Eff::some()
                }
                JokerId::Wee if cid == Some(2) && !bp => {
                    st.jokers[j].ab.chips += 8.0;
                    Eff::some()
                }
                JokerId::Photograph => {
                    let first = play.scoring.iter().copied().find(|&k| is_face(&play.cards[k], pare));
                    if first == Some(ci) {
                        Eff::xmult(2.0)
                    } else {
                        None
                    }
                }
                JokerId::EightBall if room_for_consumable(st) => {
                    if cid == Some(8) && st.roll() < prob / 4.0 {
                        add_tarot(st);
                        Eff::some()
                    } else {
                        None
                    }
                }
                JokerId::TheIdol => {
                    let t = st.targets;
                    let idol_id = if t.idol_rank == 1 { 14 } else { t.idol_rank };
                    if cid == Some(idol_id) && is_suit(&c, t.idol_suit, smeared) {
                        Eff::xmult(2.0)
                    } else {
                        None
                    }
                }
                JokerId::ScaryFace if is_face(&c, pare) => Eff::chips(30.0),
                JokerId::Smiley if is_face(&c, pare) => Eff::mult(5.0),
                JokerId::Ticket if c.enhancement == Enhancement::Gold => Eff::dollars(4),
                JokerId::Scholar if cid == Some(14) => Some(Eff { chips: 20.0, mult: 4.0, any: true, ..Default::default() }),
                JokerId::Walkie if cid == Some(10) || cid == Some(4) => {
                    Some(Eff { chips: 10.0, mult: 4.0, any: true, ..Default::default() })
                }
                JokerId::BusinessCard if is_face(&c, pare) => {
                    if st.roll() < prob / 2.0 {
                        Eff::dollars(2)
                    } else {
                        None
                    }
                }
                JokerId::Fibonacci if matches!(cid, Some(2 | 3 | 5 | 8 | 14)) => Eff::mult(8.0),
                JokerId::EvenSteven if matches!(cid, Some(x) if x <= 10 && x % 2 == 0) => Eff::mult(4.0),
                JokerId::OddTodd if matches!(cid, Some(x) if (x <= 10 && x % 2 == 1) || x == 14) => Eff::chips(31.0),
                JokerId::GreedyJoker if is_suit(&c, 1, smeared) => Eff::mult(3.0),
                JokerId::LustyJoker if is_suit(&c, 2, smeared) => Eff::mult(3.0),
                JokerId::WrathfulJoker if is_suit(&c, 0, smeared) => Eff::mult(3.0),
                JokerId::GluttonousJoker if is_suit(&c, 3, smeared) => Eff::mult(3.0),
                JokerId::RoughGem if is_suit(&c, 1, smeared) => Eff::dollars(1),
                JokerId::Onyx if is_suit(&c, 3, smeared) => Eff::mult(7.0),
                JokerId::Arrowhead if is_suit(&c, 0, smeared) => Eff::chips(50.0),
                JokerId::Bloodstone if is_suit(&c, 2, smeared) => {
                    if st.roll() < prob / 2.0 {
                        Eff::xmult(1.5)
                    } else {
                        None
                    }
                }
                JokerId::AncientJoker if is_suit(&c, st.targets.ancient_suit, smeared) => Eff::xmult(1.5),
                JokerId::Triboulet if cid == Some(12) || cid == Some(13) => Eff::xmult(2.0),
                _ => None,
            }
        }
        Ctx::Repetition(ci) => {
            let c = play.cards[ci];
            match me {
                JokerId::SockAndBuskin if is_face(&c, pare) => Eff::reps(1),
                JokerId::HangingChad if play.scoring.first() == Some(&ci) => Eff::reps(2),
                JokerId::DuskJoker if st.plays_left == 0 => Eff::reps(1),
                JokerId::Selzer => Eff::reps(1),
                JokerId::Hack if matches!(id(&c), Some(2..=5)) => Eff::reps(1),
                _ => None,
            }
        }
        Ctx::Held(hi) => {
            let c = st.hand[hi];
            match me {
                JokerId::ShootTheMoon if id(&c) == Some(12) => {
                    if c.debuffed {
                        Eff::some()
                    } else {
                        Some(Eff { mult: 13.0, any: true, ..Default::default() })
                    }
                }
                JokerId::Baron if id(&c) == Some(13) => {
                    if c.debuffed {
                        Eff::some()
                    } else {
                        Eff::xmult(1.5)
                    }
                }
                JokerId::ReservedParking if is_face(&c, pare) => {
                    if st.roll() < prob / 2.0 {
                        if c.debuffed {
                            Eff::some()
                        } else {
                            Eff::dollars(1)
                        }
                    } else {
                        None
                    }
                }
                JokerId::RaisedFist => {
                    // 手上點數最小（同點數取最後一張）的非 Stone 牌，Mult +2 × 它的點數
                    let mut best: Option<(u8, usize)> = None;
                    for (k, h) in st.hand.iter().enumerate() {
                        if h.enhancement == Enhancement::Stone {
                            continue;
                        }
                        let hid = if h.rank == 1 { 14 } else { h.rank };
                        if best.map(|(b, _)| hid <= b).unwrap_or(true) {
                            best = Some((hid, k));
                        }
                    }
                    match best {
                        Some((_, k)) if k == hi => {
                            if c.debuffed {
                                Eff::some()
                            } else {
                                Some(Eff { mult: 2.0 * nominal(&c), any: true, ..Default::default() })
                            }
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        Ctx::HeldRepetition(_) => match me {
            JokerId::Mime => Eff::reps(1),
            _ => None,
        },
        Ctx::Main => main_effect(st, play, j, me, bp, smeared, pare),
        Ctx::OtherJoker(other) => {
            if me == JokerId::BaseballCard && other != j && st.jokers[other].id.rarity() == 2 {
                Eff::xmult(1.5)
            } else {
                None
            }
        }
        Ctx::After => {
            if bp {
                return None;
            }
            match me {
                JokerId::IceCream => {
                    st.jokers[j].ab.chips -= 5.0;
                    if st.jokers[j].ab.chips <= 0.0 {
                        st.jokers[j].enabled = false;
                    }
                    Eff::some()
                }
                JokerId::Selzer => {
                    st.jokers[j].ab.n -= 1;
                    if st.jokers[j].ab.n <= 0 {
                        st.jokers[j].enabled = false;
                    }
                    Eff::some()
                }
                _ => None,
            }
        }
        Ctx::Blocked => {
            if me == JokerId::Matador && st.boss_triggered {
                Eff::dollars(8)
            } else {
                None
            }
        }
        Ctx::Destroying(ci) => {
            if bp {
                return None;
            }
            if me == JokerId::Sixth
                && play.cards.len() == 1
                && id(&play.cards[ci]) == Some(6)
                && st.hands_played_this_blind == 0
            {
                add_spectral(st);
                return Eff::some();
            }
            let _ = hand;
            None
        }
    }
}

fn before(st: &mut EnvState, play: &mut Play, j: usize, me: JokerId, bp: bool, pare: bool, prob: f64) -> Option<Eff> {
    let p = &play.poker;
    match me {
        JokerId::Spare_Trousers if !bp && (p.has(HandId::TwoPair) || p.has(HandId::FullHouse)) => {
            st.jokers[j].ab.mult += 2.0;
            Eff::some()
        }
        JokerId::SpaceJoker => {
            if st.roll() < prob / 4.0 {
                Some(Eff { level_up: true, any: true, ..Default::default() })
            } else {
                None
            }
        }
        JokerId::Square if !bp && play.cards.len() == 4 => {
            st.jokers[j].ab.chips += 4.0;
            Eff::some()
        }
        JokerId::Runner if !bp && p.has(HandId::Straight) => {
            st.jokers[j].ab.chips += 15.0;
            Eff::some()
        }
        JokerId::MidasMask if !bp => {
            let mut any = false;
            for &k in &play.scoring {
                if is_face(&play.cards[k], pare) {
                    play.cards[k].enhancement = Enhancement::Gold;
                    // 遊戲 set_ability 會重新判定 Boss debuff
                    play.cards[k].debuffed = st.boss_debuffs_card(&play.cards[k]);
                    any = true;
                }
            }
            if any {
                Eff::some()
            } else {
                None
            }
        }
        JokerId::Vampire if !bp => {
            let mut n = 0;
            for &k in &play.scoring {
                let c = &mut play.cards[k];
                if c.enhancement != Enhancement::None && !c.debuffed {
                    c.enhancement = Enhancement::None;
                    n += 1;
                    // 遊戲 set_ability 會重新判定 Boss debuff（只有被改到的牌）
                    let c = *c;
                    play.cards[k].debuffed = st.boss_debuffs_card(&c);
                }
            }
            if n > 0 {
                st.jokers[j].ab.x_mult += 0.1 * n as f64;
                Eff::some()
            } else {
                None
            }
        }
        JokerId::ToDoList if st.jokers[j].ab.n as usize == hand_game_index(play.hand) => Eff::dollars(4),
        JokerId::DNA if st.hands_played_this_blind == 0 && play.cards.len() == 1 => {
            let mut copy = play.cards[0];
            copy.face_down = false;
            copy.forced = false;
            // 遊戲：複製牌立刻放進手牌（這一手的手牌效果就算它）。手牌已滿 8 張時引擎放進牌庫，避免超出觀測格數
            if st.hand.len() < crate::game::HAND_SIZE {
                st.hand.push(copy);
            } else {
                st.deck.push(copy);
            }
            // 遊戲回傳 playing_cards_created，馬上通知所有 Joker（Hologram +0.25，這一手就算）
            joker_events::playing_cards_added(st, 1);
            Eff::some()
        }
        JokerId::RideTheBus if !bp => {
            let faces = play.scoring.iter().any(|&k| is_face(&play.cards[k], pare));
            if faces {
                st.jokers[j].ab.mult = 0.0;
            } else {
                st.jokers[j].ab.mult += 1.0;
            }
            Eff::some()
        }
        JokerId::Obelisk if !bp => {
            // 這手牌型的出牌次數嚴格多於其他所有牌型 → 歸 1；否則 +0.2
            let me_n = st.hand_type_counts[play.hand.to_index()];
            let others_ge = (0..13)
                .filter(|&h| h != play.hand.to_index() && h != 9)
                .any(|h| st.hand_type_counts[h] >= me_n);
            if others_ge {
                st.jokers[j].ab.x_mult += 0.2;
            } else {
                st.jokers[j].ab.x_mult = 1.0;
            }
            Eff::some()
        }
        JokerId::GreenJoker if !bp => {
            st.jokers[j].ab.mult += 1.0;
            Eff::some()
        }
        _ => None,
    }
}

/// HandId 的索引（RoyalFlush 不會出現）
fn hand_game_index(h: HandId) -> usize {
    h.to_index()
}

/// Joker 的主效果。遊戲先檢查三條通用規則：×Mult 大於 1（有指定牌型時要包含該牌型）、指定牌型的 +Mult、+Chips
fn main_effect(st: &mut EnvState, play: &mut Play, j: usize, me: JokerId, bp: bool, smeared: bool, pare: bool) -> Option<Eff> {
    let p = play.poker.clone();
    let money = st.money as f64;
    // Loyalty Card：每 6 手（第 6 手時）×4
    if me == JokerId::LoyaltyCard {
        let played_run: i64 = st.hand_type_counts.iter().map(|&x| x as i64).sum::<i64>() - 1;
        let every = 5i64;
        let remaining = (every - 1 - (played_run - st.jokers[j].ab.n)).rem_euclid(every + 1);
        let _ = bp;
        return if remaining == every { Eff::xmult(4.0) } else { None };
    }
    // 通用：×Mult（Hologram、Vampire、Obelisk、Duo…）
    let typed: Option<HandId> = match me {
        JokerId::The_Duo => Some(HandId::Pair),
        JokerId::The_Trio => Some(HandId::ThreeKind),
        JokerId::The_Family => Some(HandId::FourKind),
        JokerId::The_Order => Some(HandId::Straight),
        JokerId::The_Tribe => Some(HandId::Flush),
        _ => None,
    };
    let x = live_x_mult(st, j, me);
    if me != JokerId::Seeing_Double && x > 1.0 && typed.map(|h| p.has(h)).unwrap_or(true) {
        return Eff::xmult(x);
    }
    // 通用：指定牌型 +Mult / +Chips
    let t_mult = match me {
        JokerId::JollyJoker => Some((HandId::Pair, 8.0)),
        JokerId::ZanyJoker => Some((HandId::ThreeKind, 12.0)),
        JokerId::MadJoker => Some((HandId::TwoPair, 10.0)),
        JokerId::CrazyJoker => Some((HandId::Straight, 12.0)),
        JokerId::DrollJoker => Some((HandId::Flush, 10.0)),
        _ => None,
    };
    if let Some((h, m)) = t_mult {
        return if p.has(h) { Eff::mult(m) } else { None };
    }
    let t_chips = match me {
        JokerId::SlyJoker => Some((HandId::Pair, 50.0)),
        JokerId::WilyJoker => Some((HandId::ThreeKind, 100.0)),
        JokerId::CleverJoker => Some((HandId::TwoPair, 80.0)),
        JokerId::DeviousJoker => Some((HandId::Straight, 100.0)),
        JokerId::CraftyJoker => Some((HandId::Flush, 80.0)),
        _ => None,
    };
    if let Some((h, c)) = t_chips {
        return if p.has(h) { Eff::chips(c) } else { None };
    }
    let ab = st.jokers[j].ab.clone();
    match me {
        JokerId::HalfJoker if play.cards.len() <= 3 => Eff::mult(20.0),
        JokerId::AbstractJoker => Eff::mult(3.0 * st.jokers.len() as f64),
        JokerId::Acrobat if st.plays_left == 0 => Eff::xmult(3.0),
        JokerId::MysticSummit if st.discards_left == 0 => Eff::mult(15.0),
        JokerId::Misprint => {
            let r = match st.fixed_roll {
                Some(r) => (r * 24.0).floor().min(23.0),
                None => st.rng.gen_range(0..=23) as f64,
            };
            Eff::mult(r)
        }
        JokerId::Banner if st.discards_left > 0 => Eff::chips(30.0 * st.discards_left as f64),
        JokerId::Stuntman => Eff::chips(250.0),
        JokerId::Matador if st.boss_triggered => Eff::dollars(8),
        JokerId::Supernova => Eff::mult(st.hand_type_counts[play.hand.to_index()] as f64),
        JokerId::Ceremonial if ab.mult > 0.0 => Eff::mult(ab.mult),
        JokerId::Vagabond if room_for_consumable(st) && money <= 4.0 => {
            add_tarot(st);
            Eff::some()
        }
        JokerId::SuperPosition if room_for_consumable(st) => {
            let aces = play.scoring.iter().any(|&k| id(&play.cards[k]) == Some(14));
            if aces && p.has(HandId::Straight) {
                add_tarot(st);
                Eff::some()
            } else {
                None
            }
        }
        JokerId::Seance if room_for_consumable(st) && p.has(HandId::StraightFlush) => {
            add_spectral(st);
            Eff::some()
        }
        JokerId::Flower_Pot => {
            // 遊戲順序：先看非 Wild（不管 debuff），每張只算第一個「還沒出現」且符合的花色（紅心、方塊、黑桃、梅花）；
            // 再看 Wild（被 debuff 的 Wild 不算）
            let order = [2u8, 1, 0, 3];
            let mut seen = [false; 4];
            for pass_wild in [false, true] {
                for &k in &play.scoring {
                    let c = &play.cards[k];
                    if (c.enhancement == Enhancement::Wild) != pass_wild {
                        continue;
                    }
                    for (oi, &s) in order.iter().enumerate() {
                        let ok = if pass_wild { is_suit(c, s, smeared) } else { is_suit_bypass(c, s, smeared) };
                        if ok && !seen[oi] {
                            seen[oi] = true;
                            break;
                        }
                    }
                }
            }
            if seen.iter().all(|&b| b) {
                Eff::xmult(3.0)
            } else {
                None
            }
        }
        JokerId::Seeing_Double => {
            // 非 Wild：每張符合的花色都 +1；Wild：依 梅花、方塊、黑桃、紅心 找第一個還沒出現的
            let mut cnt = [0u32; 4];
            for &k in &play.scoring {
                let c = &play.cards[k];
                if c.enhancement != Enhancement::Wild {
                    for s in 0..4u8 {
                        if is_suit(c, s, smeared) {
                            cnt[s as usize] += 1;
                        }
                    }
                }
            }
            for &k in &play.scoring {
                let c = &play.cards[k];
                if c.enhancement == Enhancement::Wild {
                    for s in [3u8, 1, 0, 2] {
                        if is_suit(c, s, smeared) && cnt[s as usize] == 0 {
                            cnt[s as usize] += 1;
                            break;
                        }
                    }
                }
            }
            if (cnt[2] > 0 || cnt[1] > 0 || cnt[0] > 0) && cnt[3] > 0 {
                Eff::xmult(2.0)
            } else {
                None
            }
        }
        JokerId::Wee => Eff::chips(ab.chips),
        JokerId::Castle if ab.chips > 0.0 => Eff::chips(ab.chips),
        JokerId::BlueJoker if !st.deck.is_empty() => Eff::chips(2.0 * st.deck.len() as f64),
        JokerId::Erosion => {
            let n = full_deck(st, play).count() as i32;
            let diff = st.starting_deck_size - n;
            if diff > 0 {
                Eff::mult(4.0 * diff as f64)
            } else {
                None
            }
        }
        JokerId::Square => Eff::chips(ab.chips),
        JokerId::Runner => Eff::chips(ab.chips),
        JokerId::IceCream => Eff::chips(ab.chips),
        JokerId::Stone => {
            let n = play.stone_tally;
            if n > 0 {
                Eff::chips(25.0 * n as f64)
            } else {
                None
            }
        }
        JokerId::SteelJoker => {
            let n = play.steel_tally;
            if n > 0 {
                Eff::xmult(1.0 + 0.2 * n as f64)
            } else {
                None
            }
        }
        JokerId::Bull if money > 0.0 => Eff::chips(2.0 * money),
        JokerId::DriversLicense => {
            let n = play.driver_tally;
            if n >= 16 {
                Eff::xmult(3.0)
            } else {
                None
            }
        }
        JokerId::Blackboard => {
            let all_black = st.hand.iter().all(|c| {
                crate::game::poker::is_suit_for_flush(c, 3, smeared) || crate::game::poker::is_suit_for_flush(c, 0, smeared)
            });
            if all_black {
                Eff::xmult(3.0)
            } else {
                None
            }
        }
        JokerId::Swashbuckler => {
            let m = play.swash.get(j).copied().unwrap_or(0.0);
            if m > 0.0 {
                Eff::mult(m)
            } else {
                None
            }
        }
        JokerId::Joker => Eff::mult(4.0),
        JokerId::Spare_Trousers | JokerId::RideTheBus | JokerId::Flash | JokerId::Popcorn | JokerId::GreenJoker
        | JokerId::RedCard
            if ab.mult > 0.0 =>
        {
            Eff::mult(ab.mult)
        }
        JokerId::FortuneTeller if st.tarots_used_this_run > 0 => Eff::mult(st.tarots_used_this_run as f64),
        JokerId::Gros_Michel => Eff::mult(15.0),
        JokerId::Cavendish => Eff::xmult(3.0),
        JokerId::Card_Sharp => {
            let n = st.played_hand_types.iter().filter(|&&h| h == play.hand.to_index()).count();
            if n > 1 {
                Eff::xmult(3.0)
            } else {
                None
            }
        }
        JokerId::Bootstraps => {
            let k = (money / 5.0).floor();
            if k >= 1.0 {
                Eff::mult(2.0 * k)
            } else {
                None
            }
        }
        _ => {
            let _ = pare;
            None
        }
    }
}

/// 遊戲 ability.x_mult 的即時值（Throwback、Joker Stencil 由遊戲每幀重算）
fn live_x_mult(st: &EnvState, j: usize, me: JokerId) -> f64 {
    match me {
        JokerId::Throwback => 1.0 + 0.25 * st.blinds_skipped as f64,
        JokerId::Stencil => {
            let limit = st.effective_joker_slot_limit() as f64;
            let stencils = st.jokers.iter().filter(|o| o.id == JokerId::Stencil).count() as f64;
            (limit - st.jokers.len() as f64) + stencils
        }
        JokerId::The_Duo => 2.0,
        JokerId::The_Trio => 3.0,
        JokerId::The_Family => 4.0,
        JokerId::The_Order => 3.0,
        JokerId::The_Tribe => 2.0,
        _ => st.jokers[j].ab.x_mult,
    }
}

fn apply(chips: &mut f64, mult: &mut f64, st: &mut EnvState, e: &Eff) {
    if e.chips != 0.0 {
        *chips += e.chips;
    }
    if e.mult != 0.0 {
        *mult += e.mult;
    }
    if e.dollars != 0 {
        st.money += e.dollars;
    }
    if e.x_mult != 0.0 {
        *mult *= e.x_mult;
    }
}

/// 一張計分牌本身一次觸發的效果（遊戲 eval_card 的 G.play 部分）：回傳 (效果, 版本 (chips, mult, ×mult))
fn card_play_effect(st: &mut EnvState, play: &mut Play, ci: usize) -> (Eff, (f64, f64, f64)) {
    let c = play.cards[ci];
    let prob = st.probability_normal();
    let mut e = Eff { any: true, ..Default::default() };
    e.chips = card_chips(&c);
    match c.enhancement {
        Enhancement::Mult => e.mult = 4.0,
        Enhancement::Lucky => {
            if st.roll() < prob / 5.0 {
                e.mult = 20.0;
                play.lucky_trigger = true;
            }
        }
        _ => {}
    }
    if c.enhancement == Enhancement::Glass {
        e.x_mult = 2.0;
    }
    let mut dollars = 0;
    if c.seal == Seal::Gold {
        dollars += 3;
    }
    if c.enhancement == Enhancement::Lucky && st.roll() < prob / 15.0 {
        dollars += 20;
        play.lucky_trigger = true;
    }
    e.dollars = dollars;
    let ed = match c.edition {
        Edition::Foil => (50.0, 0.0, 0.0),
        Edition::Holographic => (0.0, 10.0, 0.0),
        Edition::Polychrome => (0.0, 0.0, 1.5),
        _ => (0.0, 0.0, 0.0),
    };
    (e, ed)
}

/// 計分（遊戲 evaluate_play）。呼叫前：打出的牌已從 state.hand 移出、plays_left 已減 1、Boss 的 press_play 已處理。
/// `blocked`：Boss 的 debuff_hand 擋下這手（呼叫端判斷，因為要先處理 The Arm / The Ox）。
pub fn evaluate_play(st: &mut EnvState, cards: Vec<Card>, blocked: bool) -> (PlayOutcome, Vec<Card>) {
    let rules = PokerRules {
        four_fingers: has(st, JokerId::FourFingers),
        shortcut: has(st, JokerId::Shortcut),
        smeared: has(st, JokerId::Smeared),
    };
    let poker = evaluate(&cards, &rules);
    let mut scoring = poker.scoring.clone();
    if has(st, JokerId::Splash) {
        scoring = (0..cards.len()).collect();
    } else {
        for (k, c) in cards.iter().enumerate() {
            if c.enhancement == Enhancement::Stone && !scoring.contains(&k) {
                scoring.push(k);
            }
        }
        scoring.sort_unstable();
    }
    let hand = poker.hand;
    let mut play = Play {
        cards,
        scoring,
        hand,
        poker,
        lucky_trigger: false,
        steel_tally: 0,
        stone_tally: 0,
        driver_tally: 0,
        swash: Vec::new(),
    };
    play.steel_tally = full_deck(st, &play).filter(|c| c.enhancement == Enhancement::Steel).count();
    play.stone_tally = full_deck(st, &play).filter(|c| c.enhancement == Enhancement::Stone).count();
    play.driver_tally = full_deck(st, &play).filter(|c| c.enhancement != Enhancement::None).count();
    play.swash = (0..st.jokers.len())
        .map(|j| st.jokers.iter().enumerate().filter(|(k, _)| *k != j).map(|(_, o)| o.sell_value as f64).sum())
        .collect();
    st.hand_type_counts[hand.to_index()] += 1;
    st.played_hand_types.push(hand.to_index());
    let mut out = PlayOutcome { hand, blocked, joker_x: 1.0, ..Default::default() };
    let n_jokers = st.jokers.len();

    if blocked {
        for j in 0..n_jokers {
            if let Some(e) = calc(st, &mut play, j, Ctx::Blocked, 0) {
                st.money += e.dollars;
            }
        }
    } else {
        // 出牌前
        for j in 0..st.jokers.len() {
            if let Some(e) = calc(st, &mut play, j, Ctx::Before, 0) {
                if e.level_up {
                    st.hand_levels.upgrade(hand.to_index());
                }
                st.money += e.dollars;
            }
        }
        let (mut chips, mut mult) = st.hand_levels.values(hand.to_index());
        out.add_mult_total = mult;
        if st.active_boss() == Some(BossBlind::TheFlint) {
            st.boss_triggered = true; // 遊戲：The Flint 減半時算「觸發」（Matador）
            mult = (mult * 0.5 + 0.5).floor().max(1.0);
            chips = (chips * 0.5 + 0.5).floor().max(0.0);
        }

        // 計分牌
        for si in 0..play.scoring.len() {
            let ci = play.scoring[si];
            if play.cards[ci].debuffed {
                st.boss_triggered = true;
                continue;
            }
            let mut reps = 1u32;
            if play.cards[ci].seal == Seal::Red {
                reps += 1;
            }
            for j in 0..st.jokers.len() {
                if let Some(e) = calc(st, &mut play, j, Ctx::Repetition(ci), 0) {
                    reps += e.reps;
                }
            }
            for _ in 0..reps {
                play.lucky_trigger = false;
                let (e, ed) = card_play_effect(st, &mut play, ci);
                let mut joker_effs = Vec::new();
                for j in 0..st.jokers.len() {
                    if let Some(je) = calc(st, &mut play, j, Ctx::Individual(ci), 0) {
                        joker_effs.push(je);
                    }
                }
                if play.lucky_trigger {
                    out.lucky_triggers += 1;
                }
                apply(&mut chips, &mut mult, st, &e);
                chips += ed.0;
                mult += ed.1;
                if ed.2 != 0.0 {
                    mult *= ed.2;
                }
                out.add_mult_total += e.mult + ed.1;
                for je in &joker_effs {
                    apply(&mut chips, &mut mult, st, je);
                    out.joker_chips += je.chips;
                    out.joker_mult += je.mult;
                    out.add_mult_total += je.mult;
                    if je.x_mult != 0.0 {
                        out.joker_x *= je.x_mult;
                    }
                }
            }
        }

        // 留在手上的牌
        for hi in 0..st.hand.len() {
            let mut reps = 1u32;
            let mut k = 0u32;
            while k < reps {
                let c = st.hand[hi];
                let steel = c.enhancement == Enhancement::Steel && !c.debuffed;
                let mut effs = Vec::new();
                for j in 0..st.jokers.len() {
                    if let Some(e) = calc(st, &mut play, j, Ctx::Held(hi), 0) {
                        effs.push(e);
                    }
                }
                if k == 0 && (steel || !effs.is_empty()) {
                    if c.seal == Seal::Red && !c.debuffed {
                        reps += 1;
                    }
                    for j in 0..st.jokers.len() {
                        if let Some(e) = calc(st, &mut play, j, Ctx::HeldRepetition(hi), 0) {
                            reps += e.reps;
                        }
                    }
                }
                if steel {
                    mult *= 1.5;
                }
                for e in &effs {
                    st.money += e.dollars;
                    mult += e.mult;
                    out.joker_mult += e.mult;
                    out.add_mult_total += e.mult;
                    if e.x_mult != 0.0 {
                        mult *= e.x_mult;
                        out.joker_x *= e.x_mult;
                    }
                }
                k += 1;
            }
        }

        // Joker（與消耗品）
        for j in 0..st.jokers.len() {
            let active = st.jokers[j].is_active();
            let ed = st.jokers[j].edition;
            if active {
                match ed {
                    Edition::Foil => {
                        chips += 50.0;
                        out.joker_chips += 50.0;
                    }
                    Edition::Holographic => {
                        mult += 10.0;
                        out.joker_mult += 10.0;
                        out.add_mult_total += 10.0;
                    }
                    _ => {}
                }
            }
            if let Some(e) = calc(st, &mut play, j, Ctx::Main, 0) {
                // 遊戲順序：+mult → +chips → ×mult；金錢在效果裡直接給
                mult += e.mult;
                chips += e.chips;
                out.joker_mult += e.mult;
                out.add_mult_total += e.mult;
                out.joker_chips += e.chips;
                st.money += e.dollars;
                if e.x_mult != 0.0 {
                    mult *= e.x_mult;
                    out.joker_x *= e.x_mult;
                }
            }
            for v in 0..st.jokers.len() {
                if let Some(e) = calc(st, &mut play, v, Ctx::OtherJoker(j), 0) {
                    if e.x_mult != 0.0 {
                        mult *= e.x_mult;
                        out.joker_x *= e.x_mult;
                    }
                }
            }
            if active && ed == Edition::Polychrome {
                mult *= 1.5;
                out.joker_x *= 1.5;
            }
        }
        if st.voucher_effects.has(crate::game::VoucherId::Observatory) {
            let planet = PlanetId::from_hand_type_index(hand.to_index());
            for item in st.consumables.items.clone() {
                if let (Consumable::Planet(pl), Some(want)) = (item, planet) {
                    if pl == want {
                        mult *= 1.5;
                    }
                }
            }
        }

        // 牌組最後一步：Plasma Deck 平衡
        if st.deck_type.uses_plasma_scoring() {
            let tot = chips + mult;
            chips = (tot / 2.0).floor();
            mult = (tot / 2.0).floor();
        }

        // 摧毀計分牌
        let prob = st.probability_normal();
        let mut shattered_faces = 0;
        let mut shattered = 0;
        for si in 0..play.scoring.len() {
            let ci = play.scoring[si];
            let mut destroyed = false;
            for j in 0..st.jokers.len() {
                if calc(st, &mut play, j, Ctx::Destroying(ci), 0).is_some() {
                    destroyed = true;
                    break;
                }
            }
            let c = play.cards[ci];
            // 遊戲：Glass 的機率骰照擲；被摧毀的 Glass 牌（不論原因、也不論是否 debuff）都算碎掉
            let broke = c.enhancement == Enhancement::Glass && !c.debuffed && st.roll() < prob / 4.0;
            if destroyed || broke {
                out.destroyed.push(ci);
                if is_face(&c, has(st, JokerId::Pareidolia)) {
                    shattered_faces += 1;
                }
                if c.enhancement == Enhancement::Glass {
                    shattered += 1;
                }
            }
        }
        for jk in st.jokers.iter_mut().filter(|x| x.is_active()) {
            if jk.id == JokerId::Canio && shattered_faces > 0 {
                jk.ab.x_mult += shattered_faces as f64;
            }
            if jk.id == JokerId::GlassJoker && shattered > 0 {
                jk.ab.x_mult += 0.75 * shattered as f64;
            }
        }

        out.chips = chips;
        out.mult = mult;
        out.score = (chips * mult).floor();
    }

    // 出牌後
    for j in 0..st.jokers.len() {
        let _ = calc(st, &mut play, j, Ctx::After, 0);
    }
    (out, play.cards)
}

#[cfg(test)]
pub(crate) mod golden {
    use super::*;
    use crate::game::joker_rarity::from_game_key;
    use crate::game::poker::golden::card_from_json;
    use crate::game::poker::hand_from_game_name;
    use crate::game::{BlindType, DeckType, JokerSlot, Stage};
    use serde_json::Value;

    fn boss_from_key(k: &str) -> BossBlind {
        match k {
            "bl_flint" => BossBlind::TheFlint,
            "bl_plant" => BossBlind::ThePlant,
            "bl_head" => BossBlind::TheHead,
            "bl_goad" => BossBlind::TheGoad,
            "bl_window" => BossBlind::TheWindow,
            "bl_club" => BossBlind::TheClub,
            "bl_psychic" => BossBlind::ThePsychic,
            "bl_final_leaf" => BossBlind::Verdant,
            other => panic!("boss {other} not mapped"),
        }
    }

    /// 依 golden JSON 建立狀態並計分：回傳 (結果, 金錢變化)
    pub fn run_case(case: &Value) -> (PlayOutcome, i64) {
        let mut st = EnvState::new(1);
        st.deck.clear();
        st.discarded.clear();
        st.consumables.items.clear();
        st.stage = Stage::Blind;
        st.blind_type = Some(BlindType::Small);
        st.boss_blind = None;
        st.starting_deck_size = 52;
        st.hand_type_counts = [0; 13];
        st.played_hand_types.clear();
        st.hands_played_this_blind = 0;
        st.money = case["dollars"].as_i64().unwrap_or(0);
        st.plays_left = case["hands_left"].as_i64().unwrap_or(3) as i32;
        st.discards_left = case["discards_left"].as_i64().unwrap_or(3) as i32;
        st.fixed_roll = case["roll"].as_f64();
        st.tarots_used_this_run = case["tarots_used"].as_i64().unwrap_or(0) as i32;
        st.blinds_skipped = case["skips"].as_i64().unwrap_or(0) as i32;
        if case["deck"].as_str() == Some("b_plasma") {
            st.deck_type = DeckType::Plasma;
        } else {
            st.deck_type = DeckType::Red;
        }
        let t = &case["targets"];
        if t.is_object() {
            st.targets.ancient_suit = t["ancient_suit"].as_u64().unwrap() as u8;
            st.targets.idol_rank = t["idol_rank"].as_u64().unwrap() as u8;
            st.targets.idol_suit = t["idol_suit"].as_u64().unwrap() as u8;
            st.targets.castle_suit = t["castle_suit"].as_u64().unwrap() as u8;
            st.targets.mail_rank = t["mail_rank"].as_u64().unwrap() as u8;
        }
        st.hand_levels = crate::game::HandLevels::new();
        if let Some(levels) = case["levels"].as_object() {
            for (name, lv) in levels {
                let h = hand_from_game_name(name).unwrap().to_index();
                for _ in 1..lv.as_u64().unwrap() {
                    st.hand_levels.upgrade(h);
                }
            }
        }
        st.jokers = case["jokers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| {
                let id = from_game_key(j["key"].as_str().unwrap()).expect("joker key");
                let mut s = JokerSlot::new(id);
                // 遊戲 set_cost：價格 = 基礎價 + 版本加價（Foil 2、Holo 3、Poly 5），售價 = max(1, ⌊價格 / 2⌋)
                let extra = match j["ed"].as_str() {
                    Some("foil") => 2,
                    Some("holo") => 3,
                    Some("polychrome") => 5,
                    _ => 0,
                };
                s.sell_value = ((crate::game::joker_rarity::official_cost(id).unwrap_or(1) + extra) / 2).max(1);
                if let Some(x) = j["chips"].as_f64() {
                    s.ab.chips = x;
                }
                if let Some(x) = j["mult"].as_f64() {
                    s.ab.mult = x;
                }
                if let Some(x) = j["x_mult"].as_f64() {
                    s.ab.x_mult = x;
                }
                if let Some(x) = j["n"].as_i64() {
                    s.ab.n = x;
                }
                s.edition = match j["ed"].as_str() {
                    Some("foil") => Edition::Foil,
                    Some("holo") => Edition::Holographic,
                    Some("polychrome") => Edition::Polychrome,
                    _ => Edition::Base,
                };
                s.debuffed = j["debuff"].as_bool().unwrap_or(false);
                s
            })
            .collect();
        st.hand = case["held"].as_array().map(|a| a.iter().map(card_from_json).collect()).unwrap_or_default();
        let mut play: Vec<Card> = case["play"].as_array().unwrap().iter().map(card_from_json).collect();
        let mut blocked = false;
        st.boss_triggered = false;
        if let Some(b) = case["blind"].as_str() {
            let boss = boss_from_key(b);
            st.blind_type = Some(BlindType::Boss);
            st.boss_blind = Some(boss);
            st.refresh_card_debuffs();
            for c in &mut play {
                c.debuffed = st.boss_debuffs_card(c);
            }
            if boss == BossBlind::ThePsychic && play.len() < 5 {
                blocked = true;
                st.boss_triggered = true;
            }
        }
        let before = st.money;
        let (out, _) = evaluate_play(&mut st, play, blocked);
        (out, st.money - before)
    }

    pub fn check(cases: &[Value]) -> Vec<String> {
        let mut bad = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let e = &case["expect"];
            let (out, dm) = run_case(case);
            let want_hand = hand_from_game_name(e["hand"].as_str().unwrap()).unwrap();
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.abs().max(1.0);
            let ok = out.hand == want_hand
                && close(out.chips, e["chips"].as_f64().unwrap())
                && close(out.mult, e["mult"].as_f64().unwrap())
                && close(out.score, e["score"].as_f64().unwrap())
                && dm == e["dollars"].as_i64().unwrap();
            if !ok {
                let jk: Vec<&str> = case["jokers"].as_array().unwrap().iter().map(|j| j["key"].as_str().unwrap()).collect();
                bad.push(format!(
                    "#{i} jokers={jk:?}\n   want {} chips={} mult={} score={} $={}\n   got  {:?} chips={} mult={} score={} $={}",
                    e["hand"], e["chips"], e["mult"], e["score"], e["dollars"], out.hand, out.chips, out.mult, out.score, dm
                ));
            }
        }
        bad
    }

    #[test]
    fn e_scoring_matches_the_game() {
        let data: Value = serde_json::from_str(include_str!("../../golden/scoring.json")).unwrap();
        let cases = data["cases"].as_array().unwrap();
        assert!(cases.len() >= 200);
        let bad = check(cases);
        assert!(bad.is_empty(), "{} of {} mismatches:\n{}", bad.len(), cases.len(), bad.iter().take(8).cloned().collect::<Vec<_>>().join("\n"));
    }

    /// 本機對拍：FUZZ_FILE=/tmp/x.json cargo test --release --lib fuzz_scoring -- --ignored --nocapture
    #[test]
    #[ignore]
    fn fuzz_scoring_against_file() {
        let path = std::env::var("FUZZ_FILE").expect("FUZZ_FILE");
        let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cases = data["cases"].as_array().unwrap();
        let bad = check(cases);
        println!("{} of {} mismatches", bad.len(), cases.len());
        for b in bad.iter().take(15) {
            println!("{b}");
        }
        assert!(bad.is_empty());
    }
}
