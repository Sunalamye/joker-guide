//! Joker 在計分以外的時機（稽核 F）：設定 Blind、棄牌、回合結束、結算的錢、商店事件、消耗品、加牌與毀牌。
//! 行為依 Balatro 1.0.1o 的 calculate_joker，以自己的話重寫。計分中的效果在 pipeline.rs。
//!
//! Joker 由左到右處理。Blueprint / Brainstorm 只在遊戲允許複製的效果上複製（遊戲以 `context.blueprint`
//! 擋掉的效果——多半是 Joker 改自己數值的那些——不會被複製）。

use rand::seq::SliceRandom;
use rand::Rng;

use crate::game::cards::{Card, Enhancement, Seal};
use crate::game::consumables::{Consumable, PlanetId, SpectralId, TarotId};
use crate::game::joker::{JokerId, JokerSlot};
use crate::game::jokers::{id, is_face, is_suit};

use super::state::{ConsumableKind, EnvState};

/// Blueprint / Brainstorm 最後複製到哪張（路上有被 debuff 的就沒有）
pub fn copy_target(st: &EnvState, j: usize) -> Option<usize> {
    let mut cur = j;
    for _ in 0..=st.jokers.len() {
        let next = match st.jokers[cur].id {
            JokerId::Blueprint => cur + 1,
            JokerId::Brainstorm => 0,
            _ => return Some(cur),
        };
        if next >= st.jokers.len() || next == cur || !st.jokers[next].is_active() {
            return None;
        }
        cur = next;
    }
    None
}

/// (實際作用的 Joker 索引, 是否為複製) 由左到右；被 debuff 的跳過
fn actors(st: &EnvState) -> Vec<(usize, bool)> {
    let mut v = Vec::new();
    for j in 0..st.jokers.len() {
        if !st.jokers[j].is_active() {
            continue;
        }
        match st.jokers[j].id {
            JokerId::Blueprint | JokerId::Brainstorm => {
                if let Some(t) = copy_target(st, j) {
                    v.push((t, true));
                }
            }
            _ => v.push((j, false)),
        }
    }
    v
}

fn add_tarot(st: &mut EnvState) {
    st.create_consumable(ConsumableKind::Tarot, &[]);
}

fn add_spectral(st: &mut EnvState) {
    st.create_consumable(ConsumableKind::Spectral, &[]);
}

fn smeared(st: &EnvState) -> bool {
    st.jokers.iter().any(|j| j.is_active() && j.id == JokerId::Smeared)
}

fn pareidolia(st: &EnvState) -> bool {
    st.jokers.iter().any(|j| j.is_active() && j.id == JokerId::Pareidolia)
}

/// 每回合的目標牌（遊戲在開局與每個回合結束時重抽）：
/// Idol / Mail-In / Castle 從牌組裡的非 Stone 牌抽一張；Ancient Joker 從「與上一回合不同」的三個花色抽
pub fn reset_round_targets(st: &mut EnvState) {
    let pool: Vec<Card> = st
        .deck
        .iter()
        .chain(st.hand.iter())
        .chain(st.discarded.iter())
        .filter(|c| c.enhancement != Enhancement::Stone)
        .copied()
        .collect();
    let pick = |st: &mut EnvState| -> Option<Card> {
        if pool.is_empty() {
            None
        } else {
            Some(pool[st.rng.gen_range(0..pool.len())])
        }
    };
    match pick(st) {
        Some(c) => {
            st.targets.idol_rank = c.rank;
            st.targets.idol_suit = c.suit;
        }
        None => {
            st.targets.idol_rank = 1;
            st.targets.idol_suit = 0;
        }
    }
    st.targets.mail_rank = pick(st).map(|c| c.rank).unwrap_or(1);
    let others: Vec<u8> = [0u8, 2, 3, 1].into_iter().filter(|&s| s != st.targets.ancient_suit).collect();
    st.targets.ancient_suit = others[st.rng.gen_range(0..others.len())];
    st.targets.castle_suit = pick(st).map(|c| c.suit).unwrap_or(0);
}

/// 設定 Blind 時的結果
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BlindStart {
    /// Chicot 停用這個 Boss
    pub chicot: bool,
    /// Burglar 觸發次數（含 Blueprint / Brainstorm）：每次 +3 出牌、棄牌歸 0
    pub burglars: i32,
}

/// 設定 Blind 時（遊戲 setting_blind）
///
/// 遊戲在這個迴圈裡只「標記」要被摧毀的 Joker（之後的事件才移除），新 Joker 也是事件裡才加入：
/// 被標記的 Joker 不再觸發，新加入的 Joker 不參加這次的事件；Riff-raff 的空位算進待處理的增減。
pub fn setting_blind(st: &mut EnvState, is_boss: bool) -> BlindStart {
    let mut res = BlindStart::default();
    let n0 = st.jokers.len();
    let mut sliced = vec![false; n0];
    let mut buffer: i64 = 0;
    let mut new_jokers = 0usize;
    let limit = st.effective_joker_slot_limit() as i64;
    for j in 0..n0 {
        if !st.jokers[j].is_active() || sliced[j] {
            continue;
        }
        let (t, bp) = match st.jokers[j].id {
            JokerId::Blueprint | JokerId::Brainstorm => match copy_target(st, j) {
                Some(t) => (t, true),
                None => continue,
            },
            _ => (j, false),
        };
        // 遊戲：被標記摧毀的 Joker 不再觸發（被複製也一樣）
        if sliced[t] {
            continue;
        }
        match st.jokers[t].id {
            JokerId::Chicot if !bp && is_boss => res.chicot = true,
            JokerId::Burglar => res.burglars += 1,
            JokerId::Madness if !bp && !is_boss => {
                st.jokers[t].ab.x_mult += 0.5;
                let victims: Vec<usize> = (0..n0)
                    .filter(|&k| k != t && !st.jokers[k].is_eternal && st.jokers[k].enabled && !sliced[k])
                    .collect();
                if let Some(&v) = victims.choose(&mut st.rng) {
                    sliced[v] = true;
                }
            }
            JokerId::RiffRaff => {
                let used = n0 as i64 + buffer;
                if used < limit {
                    let create = (limit - used).min(2);
                    buffer += create;
                    new_jokers += create as usize;
                }
            }
            JokerId::Cartomancer => add_tarot(st),
            JokerId::Ceremonial if !bp => {
                if t + 1 < n0 && !st.jokers[t + 1].is_eternal && !sliced[t + 1] {
                    sliced[t + 1] = true;
                    buffer -= 1;
                    st.jokers[t].ab.mult += 2.0 * st.jokers[t + 1].sell_value as f64;
                }
            }
            JokerId::MarbleJoker => {
                let mut c = Card::new(st.rng.gen_range(1..=13), st.rng.gen_range(0..4));
                c.enhancement = Enhancement::Stone;
                st.deck.push(c);
                playing_cards_added(st, 1);
            }
            _ => {}
        }
    }
    // 事件：移除被標記的 Joker，再加入 Riff-raff 的普通 Joker
    for k in (0..n0).rev() {
        if sliced[k] {
            st.jokers.remove(k);
        }
    }
    for _ in 0..new_jokers {
        // 遊戲的 Joker 池：已持有的不再出現（Showman 例外），每張產生後重算
        let excluded = st.joker_exclusions(&[]);
        let commons: Vec<JokerId> = JokerId::all_shop_eligible()
            .into_iter()
            .filter(|x| x.rarity() == 1 && !excluded.contains(x))
            .collect();
        if let Some(&c) = commons.choose(&mut st.rng) {
            let j = st.create_joker(c);
            st.add_joker(j);
        }
    }
    res
}

/// 加入新的牌到牌組（遊戲 playing_card_added）：Hologram 每張 +0.25
pub fn playing_cards_added(st: &mut EnvState, n: usize) {
    if n == 0 {
        return;
    }
    for j in &mut st.jokers {
        if j.is_active() && j.id == JokerId::Hologram {
            j.ab.x_mult += 0.25 * n as f64;
        }
    }
}

/// 牌被摧毀（遊戲 remove_playing_cards）：Canio 每張人頭牌 +1，Glass Joker 每張碎掉的 Glass +0.75
pub fn cards_removed(st: &mut EnvState, removed: &[Card], shattered: usize) {
    let pare = pareidolia(st);
    let faces = removed.iter().filter(|c| is_face(c, pare)).count();
    for j in &mut st.jokers {
        if !j.is_active() {
            continue;
        }
        if j.id == JokerId::Canio && faces > 0 {
            j.ab.x_mult += faces as f64;
        }
        if j.id == JokerId::GlassJoker && shattered > 0 {
            j.ab.x_mult += 0.75 * shattered as f64;
        }
    }
}

/// 棄牌（含 The Hook 的強制棄牌，`hook = true`）。回傳要摧毀的牌（Trading Card）在 cards 中的索引。
/// 呼叫前不要先改 discards_used_this_blind（Burnt Joker / Trading Card 看的是「這是不是本回合第一次棄牌」）
pub fn discard(st: &mut EnvState, cards: &[Card], hook: bool) -> Vec<usize> {
    let sm = smeared(st);
    let pare = pareidolia(st);
    let first_discard = st.discards_used_this_blind <= 0;
    // 棄牌前：Burnt Joker 升級棄掉的牌型（可被複製）
    if first_discard && !hook {
        let rules = crate::game::poker::PokerRules {
            four_fingers: st.has_joker(JokerId::FourFingers),
            shortcut: st.has_joker(JokerId::Shortcut),
            smeared: sm,
        };
        let h = crate::game::poker::evaluate(cards, &rules).hand.to_index();
        for (t, _) in actors(st) {
            if st.jokers[t].id == JokerId::BurntJoker {
                st.hand_levels.upgrade(h);
            }
        }
    }
    let mut destroyed = Vec::new();
    let n = cards.len();
    for (i, c) in cards.iter().enumerate() {
        if c.seal == Seal::Purple && !c.debuffed {
            add_tarot(st);
        }
        let last = i + 1 == n;
        let mut j = 0;
        while j < st.jokers.len() {
            if !st.jokers[j].is_active() {
                j += 1;
                continue;
            }
            let (t, bp) = match st.jokers[j].id {
                JokerId::Blueprint | JokerId::Brainstorm => match copy_target(st, j) {
                    Some(t) => (t, true),
                    None => {
                        j += 1;
                        continue;
                    }
                },
                _ => (j, false),
            };
            let cid = id(c);
            match st.jokers[t].id {
                JokerId::Ramen if !bp => {
                    if st.jokers[t].ab.x_mult - 0.01 <= 1.0 {
                        st.jokers[t].enabled = false;
                    } else {
                        st.jokers[t].ab.x_mult -= 0.01;
                    }
                }
                JokerId::Yorick if !bp => {
                    if st.jokers[t].ab.n <= 1 {
                        st.jokers[t].ab.n = 23;
                        st.jokers[t].ab.x_mult += 1.0;
                    } else {
                        st.jokers[t].ab.n -= 1;
                    }
                }
                JokerId::TradingCard if !bp && first_discard && n == 1 => {
                    st.money += 3;
                    if !destroyed.contains(&i) {
                        destroyed.push(i);
                    }
                }
                JokerId::Castle if !bp && !c.debuffed && is_suit(c, st.targets.castle_suit, sm) => {
                    st.jokers[t].ab.chips += 3.0;
                }
                JokerId::MailInRebate if !c.debuffed => {
                    let want = if st.targets.mail_rank == 1 { 14 } else { st.targets.mail_rank };
                    if cid == Some(want) {
                        st.money += 5;
                    }
                }
                JokerId::Hit_The_Road if !bp && !c.debuffed && cid == Some(11) => {
                    st.jokers[t].ab.x_mult += 0.5;
                }
                JokerId::GreenJoker if !bp && last => {
                    st.jokers[t].ab.mult = (st.jokers[t].ab.mult - 1.0).max(0.0);
                }
                JokerId::Faceless if last => {
                    if cards.iter().filter(|x| is_face(x, pare)).count() >= 3 {
                        st.money += 5;
                    }
                }
                _ => {}
            }
            j += 1;
        }
    }
    if !destroyed.is_empty() {
        let removed: Vec<Card> = destroyed.iter().map(|&i| cards[i]).collect();
        cards_removed(st, &removed, 0);
    }
    st.jokers.retain(|j| j.enabled);
    destroyed
}

/// 回合結束（打過 Blind，結算前；遊戲 end_round）：每張 Joker 依序做自己的回合結束能力，
/// 再付 Rental、算 Perishable。之後重抽每回合的目標牌
pub fn end_of_round(st: &mut EnvState, boss: bool) {
    let prob = st.probability_normal();
    let gift = st.jokers.iter().filter(|j| j.is_active() && j.id == JokerId::GiftCard).count() as i64;
    // Gift Card：消耗品的售價也 +1
    if gift > 0 {
        let n = st.consumables.items.len();
        st.consumables.extra.resize(n, 0);
        st.consumables.negative.resize(n, false);
        for e in &mut st.consumables.extra {
            *e += gift;
        }
    }
    let mut j = 0;
    while j < st.jokers.len() {
        let mut destroy = false;
        if st.jokers[j].is_active() {
            match st.jokers[j].id {
                JokerId::Campfire if boss && st.jokers[j].ab.x_mult > 1.0 => st.jokers[j].ab.x_mult = 1.0,
                JokerId::Rocket if boss => st.jokers[j].ab.n += 2,
                JokerId::TurtleBean => {
                    if st.jokers[j].ab.n - 1 <= 0 {
                        destroy = true;
                    } else {
                        st.jokers[j].ab.n -= 1;
                    }
                }
                JokerId::InvisibleJoker => st.jokers[j].ab.n += 1,
                JokerId::Popcorn => {
                    if st.jokers[j].ab.mult - 4.0 <= 0.0 {
                        destroy = true;
                    } else {
                        st.jokers[j].ab.mult -= 4.0;
                    }
                }
                JokerId::ToDoList => {
                    // 從「看得到」的牌型（基本 9 種 + 打過的隱藏牌型）中抽一個不同的
                    let cur = st.jokers[j].ab.n as usize;
                    let pool: Vec<usize> = (0..13)
                        .filter(|&h| h != 9 && h != cur && (h < 10 || st.hand_type_counts[h] > 0))
                        .collect();
                    if let Some(&h) = pool.choose(&mut st.rng) {
                        st.jokers[j].ab.n = h as i64;
                    }
                }
                JokerId::Egg => {
                    st.jokers[j].sell_value += 3;
                    st.jokers[j].extra_value += 3;
                }
                JokerId::Hit_The_Road if st.jokers[j].ab.x_mult > 1.0 => st.jokers[j].ab.x_mult = 1.0,
                JokerId::Gros_Michel => {
                    if st.roll() < prob / 6.0 {
                        destroy = true;
                        st.gros_michel_extinct = true;
                    }
                }
                JokerId::Cavendish => {
                    if st.roll() < prob / 1000.0 {
                        destroy = true;
                    }
                }
                _ => {}
            }
        }
        // Gift Card：每張持有的 Joker 售價 +1（含被 debuff 的）
        if gift > 0 && st.jokers[j].enabled {
            st.jokers[j].sell_value += gift;
            st.jokers[j].extra_value += gift;
        }
        if destroy && !st.jokers[j].is_eternal {
            st.jokers.remove(j);
            continue;
        }
        // Rental / Perishable（同一個迴圈裡、在能力之後）
        if st.jokers[j].enabled && st.jokers[j].is_rental {
            st.money -= 3;
        }
        if st.jokers[j].enabled && st.jokers[j].is_perishable && st.jokers[j].perishable_rounds > 0 {
            st.jokers[j].perishable_rounds -= 1;
            if st.jokers[j].perishable_rounds == 0 {
                st.jokers[j].debuffed = true;
            }
        }
        j += 1;
    }
    reset_round_targets(st);
}

/// 結算時 Joker 給的錢（遊戲 calculate_dollar_bonus）：Golden Joker、Cloud 9、Rocket、Satellite、Delayed Gratification
pub fn dollar_bonus(st: &EnvState) -> i64 {
    let mut total = 0;
    let nines = st
        .deck
        .iter()
        .chain(st.hand.iter())
        .chain(st.discarded.iter())
        .filter(|c| id(c) == Some(9))
        .count() as i64;
    for j in st.jokers.iter().filter(|j| j.is_active()) {
        total += match j.id {
            JokerId::GoldenJoker => 4,
            JokerId::CloudNine => nines,
            JokerId::Rocket => j.ab.n,
            // 用過的「不同」星球牌數（每種星球對應一種牌型）
            JokerId::Satellite => st.planet_used_hand_types.count_ones() as i64,
            JokerId::Delayed if st.discards_used_this_blind == 0 && st.discards_left > 0 => 2 * st.discards_left as i64,
            _ => 0,
        };
    }
    total
}

/// 用了消耗品（遊戲 using_consumeable）：Constellation（星球 +0.1）、Glass Joker（The Hanged Man 毀掉的 Glass 每張 +0.75）
pub fn consumable_used(st: &mut EnvState, used: &Consumable, glass_destroyed: usize) {
    for j in &mut st.jokers {
        if !j.is_active() {
            continue;
        }
        match (j.id, used) {
            (JokerId::Constellation, Consumable::Planet(_)) => j.ab.x_mult += 0.1,
            (JokerId::GlassJoker, Consumable::Tarot(TarotId::TheHangedMan)) if glass_destroyed > 0 => {
                j.ab.x_mult += 0.75 * glass_destroyed as f64;
            }
            _ => {}
        }
    }
}

/// 商店重抽（Flash Card +2 Mult）
pub fn shop_rerolled(st: &mut EnvState) {
    for j in &mut st.jokers {
        if j.is_active() && j.id == JokerId::Flash {
            j.ab.mult += 2.0;
        }
    }
}

/// 賣掉任何一張牌（Campfire ×0.25）
pub fn card_sold(st: &mut EnvState) {
    for j in &mut st.jokers {
        if j.is_active() && j.id == JokerId::Campfire {
            j.ab.x_mult += 0.25;
        }
    }
}

/// 跳過卡包（Red Card +3 Mult）
pub fn booster_skipped(st: &mut EnvState) {
    for j in &mut st.jokers {
        if j.is_active() && j.id == JokerId::RedCard {
            j.ab.mult += 3.0;
        }
    }
}

/// 打開卡包（Hallucination：1/2 機率給一張 Tarot，可被複製）
pub fn booster_opened(st: &mut EnvState) {
    let prob = st.probability_normal();
    for (t, _) in actors(st) {
        if st.jokers[t].id == JokerId::Hallucination && !st.consumables.is_full() && st.roll() < prob / 2.0 {
            add_tarot(st);
        }
    }
}

/// 離開商店（Perkeo：複製一張持有的消耗品，可被複製）。複製品是 Negative，不佔消耗品格
pub fn shop_ended(st: &mut EnvState) {
    for (t, _) in actors(st) {
        // 遊戲：隨機一張持有消耗品的 Negative 複製品（不佔位）
        if st.jokers[t].id == JokerId::Perkeo && !st.consumables.items.is_empty() {
            let i = st.rng.gen_range(0..st.consumables.items.len());
            let c = st.consumables.items[i];
            st.consumables.add_negative(c);
        }
    }
}

/// 一個 Blue Seal 在回合結束時給的星球（最後打出的牌型）
pub fn blue_seal_planet(st: &EnvState) -> Option<PlanetId> {
    st.played_hand_types.last().and_then(|&h| PlanetId::from_hand_type_index(h))
}

/// 新加入的 Joker 做遊戲 set_ability 時的設定：To Do List 從看得到的牌型抽一個；Loyalty Card 記下當時的總出牌數。
/// 在每一步結束時呼叫（引擎有很多地方會加入 Joker）
pub fn init_new_jokers(st: &mut EnvState) {
    let played_run: i64 = st.hand_type_counts.iter().map(|&x| x as i64).sum();
    for k in 0..st.jokers.len() {
        if st.jokers[k].ab.ready {
            continue;
        }
        st.jokers[k].ab.ready = true;
        match st.jokers[k].id {
            JokerId::ToDoList => {
                let pool: Vec<usize> =
                    (0..13).filter(|&h| h != 9 && (h < 10 || st.hand_type_counts[h] > 0)).collect();
                if let Some(&h) = pool.choose(&mut st.rng) {
                    st.jokers[k].ab.n = h as i64;
                }
            }
            JokerId::LoyaltyCard => st.jokers[k].ab.n = played_run,
            _ => {}
        }
    }
}

/// 單張 Joker 的建立時設定（買下時）
pub fn joker_added(st: &mut EnvState, j: &mut JokerSlot) {
    let _ = (st, j);
}

#[allow(dead_code)]
fn _unused(st: &mut EnvState) {
    add_spectral(st);
}

#[cfg(test)]
mod golden {
    use super::*;
    use crate::game::joker_rarity::from_game_key;
    use crate::game::poker::golden::card_from_json;
    use crate::game::poker::hand_from_game_name;
    use crate::game::{BlindType, Stage};
    use serde_json::Value;

    fn run_case(case: &Value) -> Vec<String> {
        let mut st = EnvState::new(1);
        st.deck.clear();
        st.discarded.clear();
        st.consumables.items.clear();
        st.stage = Stage::Blind;
        st.blind_type = Some(BlindType::Small);
        st.money = case["dollars"].as_i64().unwrap();
        st.discards_used_this_blind = case["discards_used"].as_i64().unwrap() as i32;
        st.targets.castle_suit = case["targets"]["castle_suit"].as_u64().unwrap() as u8;
        st.targets.mail_rank = case["targets"]["mail_rank"].as_u64().unwrap() as u8;
        st.jokers = case["jokers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| {
                let mut s = JokerSlot::new(from_game_key(j["key"].as_str().unwrap()).unwrap());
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
                s.debuffed = j["debuff"].as_bool().unwrap_or(false);
                s
            })
            .collect();
        st.hand = case["held"].as_array().unwrap().iter().map(card_from_json).collect();
        let cards: Vec<Card> = case["discard"].as_array().unwrap().iter().map(card_from_json).collect();
        let before = st.money;
        let n_jokers = st.jokers.len();
        let removed = discard(&mut st, &cards, case["hook"].as_bool().unwrap());
        let e = &case["expect"];
        let mut bad = Vec::new();
        if st.money - before != e["dollars"].as_i64().unwrap() {
            bad.push(format!("dollars {} vs {}", st.money - before, e["dollars"]));
        }
        if removed.len() as i64 != e["removed"].as_i64().unwrap() {
            bad.push(format!("removed {} vs {}", removed.len(), e["removed"]));
        }
        if st.consumables.items.len() as i64 != e["tarots"].as_i64().unwrap() {
            bad.push(format!("tarots {} vs {}", st.consumables.items.len(), e["tarots"]));
        }
        for (name, lv) in e["levels"].as_object().unwrap() {
            let h = hand_from_game_name(name).unwrap().to_index();
            if st.hand_levels.get(h) as i64 != lv.as_i64().unwrap() {
                bad.push(format!("level {name} {} vs {}", st.hand_levels.get(h), lv));
            }
        }
        let want = e["jokers"].as_array().unwrap();
        if want.len() != st.jokers.len() {
            bad.push(format!("jokers {} (from {n_jokers}) vs {}", st.jokers.len(), want.len()));
        } else {
            for (k, w) in want.iter().enumerate() {
                let j = &st.jokers[k];
                let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
                if !close(j.ab.x_mult, w["x_mult"].as_f64().unwrap()) || !close(j.ab.mult, w["mult"].as_f64().unwrap()) {
                    bad.push(format!("joker {k} {:?} mult/x {}/{} vs {}/{}", j.id, j.ab.mult, j.ab.x_mult, w["mult"], w["x_mult"]));
                }
                if let Some(c) = w["chips"].as_f64() {
                    if j.id == JokerId::Castle && !close(j.ab.chips, c) {
                        bad.push(format!("castle chips {} vs {c}", j.ab.chips));
                    }
                }
                if let Some(n) = w["n"].as_i64() {
                    if j.ab.n != n {
                        bad.push(format!("yorick {} vs {n}", j.ab.n));
                    }
                }
            }
        }
        bad
    }

    fn check(cases: &[Value]) -> Vec<String> {
        cases
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let b = run_case(c);
                if b.is_empty() {
                    None
                } else {
                    let keys: Vec<&str> = c["jokers"].as_array().unwrap().iter().map(|j| j["key"].as_str().unwrap()).collect();
                    Some(format!("#{i} {keys:?} hook={} : {}", c["hook"], b.join("; ")))
                }
            })
            .collect()
    }

    #[test]
    fn f_discard_jokers_match_the_game() {
        let data: Value = serde_json::from_str(include_str!("../../golden/discard.json")).unwrap();
        let cases = data["cases"].as_array().unwrap();
        let bad = check(cases);
        assert!(bad.is_empty(), "{} of {}:\n{}", bad.len(), cases.len(), bad.iter().take(8).cloned().collect::<Vec<_>>().join("\n"));
    }

    #[test]
    #[ignore]
    fn fuzz_discard_against_file() {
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

/// 回合結束時手上的牌（遊戲 end_round 的 get_end_of_round_effect）：Gold 牌 +$3、Blue Seal 給上一手牌型的 Planet（有空位時）。
/// 有效果的牌會被 Red Seal 與 Mime（含被 Blueprint / Brainstorm 複製）重觸發；被 debuff 的牌沒有效果
pub fn held_cards_end_of_round(st: &mut EnvState) {
    let mimes = (0..st.jokers.len())
        .filter(|&j| st.jokers[j].is_active())
        .filter(|&j| {
            let t = match st.jokers[j].id {
                JokerId::Blueprint | JokerId::Brainstorm => copy_target(st, j),
                _ => Some(j),
            };
            t.map(|t| st.jokers[t].id == JokerId::Mime).unwrap_or(false)
        })
        .count();
    let last = st.played_hand_types.last().copied();
    for i in 0..st.hand.len() {
        let c = st.hand[i];
        if c.debuffed {
            continue;
        }
        let gold = c.enhancement == Enhancement::Gold;
        let blue = c.seal == Seal::Blue;
        // 第一次：有沒有效果決定要不要重觸發
        let has_effect = gold || (blue && !st.consumables.is_full());
        if !has_effect {
            continue;
        }
        let reps = 1 + usize::from(c.seal == Seal::Red) + mimes;
        for _ in 0..reps {
            if gold {
                st.money += 3;
            }
            if blue && !st.consumables.is_full() {
                if let Some(p) = last.and_then(PlanetId::from_hand_type_index) {
                    st.consumables.add(Consumable::Planet(p));
                }
            }
        }
    }
}
