//! 引擎 0.7：Boss 規則感知＋牌型等級／Joker 計分感知的 PLAY_BEST，與合法 Joker 最佳排序。
//!
//! 所有操作皆嚴格對應 Balatro 1.0.1o 的合法玩家操作：
//! - `smart_play_best_mask`：只選取合法的出牌子集（尊重 Cerulean Bell、The Psychic、The Eye、The Mouth）。
//! - `optimize_joker_order`：僅在所有 Joker 皆正面朝上時（尊重 Amber Acorn）將 +Mult 排在 xMult 左側，
//!   並把 Blueprint 放在最強可複製 xMult 左側、Ceremonial 放最右側避免誤吞。

use crate::game::cards::{Card, Edition, Enhancement};
use crate::game::constants::{HAND_SIZE, MAX_SELECTED};
use crate::game::hand_types::HandId;
use crate::game::joker::JokerId;
use crate::game::jokers::nominal;
use crate::game::poker::{evaluate, PokerRules};
use crate::game::scoring::{best_hand_scoring_mask, CardFeat};
use crate::game::{BossBlind, JokerRules};
use crate::reward::is_xmult_joker_06;

use super::state::EnvState;

/// 判斷這張 Joker 在計分順序上是否主要提供 ×Mult
fn is_xmult_slot(j: &crate::game::JokerSlot) -> bool {
    if j.ab.x_mult > 1.0 {
        return true;
    }
    if is_xmult_joker_06(j.id as i64) {
        return true;
    }
    matches!(
        j.id,
        JokerId::Stencil
            | JokerId::LoyaltyCard
            | JokerId::SteelJoker
            | JokerId::Blackboard
            | JokerId::Constellation
            | JokerId::Cavendish
            | JokerId::Card_Sharp
            | JokerId::Madness
            | JokerId::Vampire
            | JokerId::Hologram
            | JokerId::Baron
            | JokerId::Obelisk
            | JokerId::Photograph
            | JokerId::BaseballCard
            | JokerId::AncientJoker
            | JokerId::Ramen
            | JokerId::Campfire
            | JokerId::Acrobat
            | JokerId::Throwback
            | JokerId::Bloodstone
            | JokerId::GlassJoker
            | JokerId::Flower_Pot
            | JokerId::TheIdol
            | JokerId::Seeing_Double
            | JokerId::Hit_The_Road
            | JokerId::The_Duo
            | JokerId::The_Trio
            | JokerId::The_Family
            | JokerId::The_Order
            | JokerId::The_Tribe
            | JokerId::DriversLicense
            | JokerId::Canio
            | JokerId::Triboulet
            | JokerId::Yorick
            | JokerId::Lucky_Cat
    )
}

/// 估計這張 Joker 被 Blueprint/Brainstorm 複製時的優先強度（越大越值得複製）
fn copy_priority(state: &EnvState, j: &crate::game::JokerSlot) -> f64 {
    if !j.is_active() || matches!(j.id, JokerId::Blueprint | JokerId::Brainstorm | JokerId::Ceremonial) {
        return -1.0;
    }
    let mut score = 0.0;
    if j.ab.x_mult > 1.0 {
        score += 100.0 * j.ab.x_mult;
    } else if is_xmult_slot(j) {
        score += 200.0;
    }
    if j.ab.mult > 0.0 {
        score += 2.0 * j.ab.mult;
    }
    if j.ab.chips > 0.0 {
        score += 0.2 * j.ab.chips;
    }
    match j.id {
        JokerId::Bull => score += 0.4 * state.money.max(0) as f64,
        JokerId::Bootstraps => score += 2.0 * (state.money.max(0) / 5 * 2) as f64,
        JokerId::AbstractJoker => score += 6.0 * state.jokers.len() as f64,
        JokerId::Stuntman => score += 50.0,
        JokerId::Baron | JokerId::Mime | JokerId::HangingChad | JokerId::SockAndBuskin => score += 250.0,
        _ => {}
    }
    score
}

/// 合法玩家免費拖曳排序 Joker（+Chips/+Mult 在左、Polychrome +Mult 在中、×Mult 在右、Ceremonial 最右；
/// Blueprint 緊貼最強可複製 Joker 左側）。若有任一張 Joker 面朝下（Amber Acorn），完全不動。
pub fn optimize_joker_order(state: &mut EnvState) {
    let n = state.jokers.len();
    if n <= 1 || state.jokers.iter().any(|j| j.face_down) {
        return;
    }
    let tier = |j: &crate::game::JokerSlot| -> u8 {
        if j.id == JokerId::Ceremonial {
            return 4; // 最右，避免進下一關盲注時吃掉右邊 Joker
        }
        if j.id == JokerId::Blueprint || j.id == JokerId::Brainstorm {
            return 3; // 先放右側，下面再精確貼齊目標
        }
        let xm = is_xmult_slot(j);
        let poly = j.edition == Edition::Polychrome;
        if xm {
            2
        } else if poly {
            1
        } else {
            0
        }
    };
    // 穩定排序，保留同層相對順序
    state.jokers.sort_by_key(tier);

    // 若持有 Blueprint，把每張 Blueprint 放到最強可複製 Joker 的正左側
    let bp_count = state.jokers.iter().filter(|j| j.id == JokerId::Blueprint && j.is_active()).count();
    if bp_count > 0 {
        let mut best_idx = None;
        let mut best_p = 0.0f64;
        for (i, j) in state.jokers.iter().enumerate() {
            let p = copy_priority(state, j);
            if p > best_p {
                best_p = p;
                best_idx = Some(i);
            }
        }
        if let Some(target_i) = best_idx {
            let target_id = state.jokers[target_i].id;
            let mut bps = Vec::with_capacity(bp_count);
            let mut rest = Vec::with_capacity(state.jokers.len());
            for j in state.jokers.drain(..) {
                if j.id == JokerId::Blueprint && j.is_active() {
                    bps.push(j);
                } else {
                    rest.push(j);
                }
            }
            if let Some(pos) = rest.iter().rposition(|j| j.id == target_id && j.is_active()) {
                for (k, bp) in bps.into_iter().enumerate() {
                    rest.insert(pos + k, bp);
                }
            } else {
                rest.extend(bps);
            }
            state.jokers = rest;
        }
    }
}

#[inline]
fn next_k_subset(x: u32) -> u32 {
    let c = x & x.wrapping_neg();
    let r = x + c;
    (((r ^ x) >> 2) / c) | r
}

/// 快速唯讀預估某組出牌 mask 的期望分數（不改動 state、不動 RNG）
pub fn estimate_play_score(state: &EnvState, mask: u32, pr: &PokerRules) -> (f64, usize) {
    let n = state.hand.len().min(HAND_SIZE);
    let mut played = [Card::new(1, 0); MAX_SELECTED];
    let mut plen = 0usize;
    for i in 0..n {
        if ((mask >> i) & 1) == 1 && plen < MAX_SELECTED {
            played[plen] = state.hand[i];
            plen += 1;
        }
    }
    if plen == 0 {
        return (0.0, 0);
    }

    let res = evaluate(&played[..plen], pr);
    let hand_idx = res.hand.to_index();

    // Boss 規則擋下 → 0 分
    let boss_now = state.active_boss();
    if boss_now.map(|b| b.requires_five_cards() && plen < 5).unwrap_or(false) {
        return (0.0, hand_idx);
    }
    if boss_now == Some(BossBlind::TheEye) && state.played_hand_types.contains(&hand_idx) {
        return (0.0, hand_idx);
    }
    if boss_now == Some(BossBlind::TheMouth) && state.first_hand_type.map(|h| h != hand_idx).unwrap_or(false) {
        return (0.0, hand_idx);
    }

    let (mut chips, mut mult) = state.hand_levels.values(hand_idx);
    if boss_now == Some(BossBlind::TheFlint) {
        chips = (chips * 0.5).max(1.0);
        mult = (mult * 0.5).max(1.0);
    }

    let splash = state.has_joker(JokerId::Splash);
    let mut is_scoring = [false; MAX_SELECTED];
    if splash {
        for b in &mut is_scoring[..plen] {
            *b = true;
        }
    } else {
        for &si in &res.scoring {
            if si < plen {
                is_scoring[si] = true;
            }
        }
        for i in 0..plen {
            if played[i].enhancement == Enhancement::Stone {
                is_scoring[i] = true;
            }
        }
    }

    let has_photo = state.has_joker(JokerId::Photograph);
    let has_chad = state.has_joker(JokerId::HangingChad);
    let has_smiley = state.has_joker(JokerId::Smiley);
    let has_scary = state.has_joker(JokerId::ScaryFace);
    let has_even = state.has_joker(JokerId::EvenSteven);
    let has_odd = state.has_joker(JokerId::OddTodd);
    let has_scholar = state.has_joker(JokerId::Scholar);
    let has_fib = state.has_joker(JokerId::Fibonacci);
    let pareidolia = state.has_joker(JokerId::Pareidolia);
    let mut first_scoring = true;
    let mut first_face_done = false;

    for i in 0..plen {
        if !is_scoring[i] {
            continue;
        }
        let c = &played[i];
        if c.debuffed {
            first_scoring = false;
            continue;
        }
        let mut reps = 1usize;
        if c.seal == crate::game::cards::Seal::Red {
            reps += 1;
        }
        if first_scoring && has_chad {
            reps += 2;
        }
        first_scoring = false;

        let is_face = pareidolia || matches!(c.rank, 11..=13);
        for _ in 0..reps {
            if c.enhancement == Enhancement::Stone {
                chips += 50.0;
            } else {
                chips += nominal(c) + c.bonus_chips as f64;
                if c.enhancement == Enhancement::Bonus {
                    chips += 30.0;
                } else if c.enhancement == Enhancement::Mult {
                    mult += 4.0;
                } else if c.enhancement == Enhancement::Glass {
                    mult *= 2.0;
                }
            }
            match c.edition {
                Edition::Foil => chips += 50.0,
                Edition::Holographic => mult += 10.0,
                Edition::Polychrome => mult *= 1.5,
                _ => {}
            }
            if is_face {
                if has_scary {
                    chips += 30.0;
                }
                if has_smiley {
                    mult += 5.0;
                }
                if has_photo && !first_face_done {
                    mult *= 2.0;
                    first_face_done = true;
                }
            }
            if has_even && matches!(c.rank, 2 | 4 | 6 | 8 | 10) {
                mult += 4.0;
            }
            if has_odd && matches!(c.rank, 1 | 3 | 5 | 7 | 9) {
                chips += 31.0;
            }
            if has_scholar && c.rank == 1 {
                chips += 20.0;
                mult += 4.0;
            }
            if has_fib && matches!(c.rank, 1 | 2 | 3 | 5 | 8) {
                mult += 8.0;
            }
        }
    }

    // 留在手上的牌（Steel / Baron / Shoot the Moon / Raised Fist）
    let has_baron = state.has_joker(JokerId::Baron);
    let has_shoot = state.has_joker(JokerId::ShootTheMoon);
    let has_mime = state.has_joker(JokerId::Mime);
    let mut all_held_black = true;
    let mut min_held_rank = 99u8;
    for i in 0..n {
        if ((mask >> i) & 1) == 1 {
            continue;
        }
        let c = &state.hand[i];
        if c.debuffed {
            continue;
        }
        if c.enhancement != Enhancement::Wild && !matches!(c.suit, 0 | 2) {
            // 0 = Spades, 2 = Clubs（Balatro Blackboard 判定）
            all_held_black = false;
        }
        if c.enhancement != Enhancement::Stone {
            let rv = if c.rank == 1 { 11 } else { c.rank.min(10) };
            min_held_rank = min_held_rank.min(rv);
        }
        let reps = 1 + usize::from(c.seal == crate::game::cards::Seal::Red) + usize::from(has_mime);
        for _ in 0..reps {
            if c.enhancement == Enhancement::Steel {
                mult *= 1.5;
            }
            if has_baron && c.rank == 13 {
                mult *= 1.5;
            }
            if has_shoot && c.rank == 12 {
                mult += 13.0;
            }
        }
    }

    // Joker 由左到右快速估算
    let contains = &res.contains;
    for j in &state.jokers {
        if !j.is_active() {
            continue;
        }
        match j.edition {
            Edition::Foil => chips += 50.0,
            Edition::Holographic => mult += 10.0,
            _ => {}
        }
        // 累積型數值
        if j.ab.chips > 0.0 {
            chips += j.ab.chips;
        }
        if j.ab.mult > 0.0 {
            mult += j.ab.mult;
        }
        match j.id {
            JokerId::JollyJoker if contains[HandId::Pair.to_index()] => mult += 8.0,
            JokerId::ZanyJoker if contains[HandId::ThreeKind.to_index()] => mult += 12.0,
            JokerId::MadJoker if contains[HandId::TwoPair.to_index()] => mult += 10.0,
            JokerId::CrazyJoker if contains[HandId::Straight.to_index()] => mult += 12.0,
            JokerId::DrollJoker if contains[HandId::Flush.to_index()] => mult += 10.0,
            JokerId::SlyJoker if contains[HandId::Pair.to_index()] => chips += 50.0,
            JokerId::WilyJoker if contains[HandId::ThreeKind.to_index()] => chips += 100.0,
            JokerId::CleverJoker if contains[HandId::TwoPair.to_index()] => chips += 80.0,
            JokerId::DeviousJoker if contains[HandId::Straight.to_index()] => chips += 100.0,
            JokerId::CraftyJoker if contains[HandId::Flush.to_index()] => chips += 80.0,
            JokerId::HalfJoker if plen <= 3 => mult += 20.0,
            JokerId::Square if plen == 4 => chips += 4.0,
            JokerId::Spare_Trousers if contains[HandId::TwoPair.to_index()] => mult += 2.0,
            JokerId::AbstractJoker => mult += 3.0 * state.jokers.len() as f64,
            JokerId::Banner => chips += 30.0 * state.discards_left.max(0) as f64,
            JokerId::BlueJoker => chips += 2.0 * state.deck.len() as f64,
            JokerId::Bull => chips += 2.0 * state.money.max(0) as f64,
            JokerId::Bootstraps => mult += 2.0 * (state.money.max(0) / 5) as f64,
            JokerId::Stuntman => chips += 250.0,
            JokerId::Misprint => mult += 11.5,
            JokerId::RaisedFist if min_held_rank < 99 => mult += 2.0 * min_held_rank as f64,
            JokerId::Supernova => mult += (state.hand_type_counts.get(hand_idx).copied().unwrap_or(0) + 1) as f64,
            JokerId::The_Duo if contains[HandId::Pair.to_index()] => mult *= 2.0,
            JokerId::The_Trio if contains[HandId::ThreeKind.to_index()] => mult *= 3.0,
            JokerId::The_Family if contains[HandId::FourKind.to_index()] => mult *= 4.0,
            JokerId::The_Order if contains[HandId::Straight.to_index()] => mult *= 3.0,
            JokerId::The_Tribe if contains[HandId::Flush.to_index()] => mult *= 2.0,
            JokerId::Card_Sharp if state.played_hand_types.contains(&hand_idx) => mult *= 3.0,
            JokerId::Acrobat if state.plays_left == 1 => mult *= 3.0,
            JokerId::Blackboard if all_held_black => mult *= 3.0,
            JokerId::Cavendish => mult *= 3.0,
            JokerId::Throwback => mult *= 1.0 + 0.25 * state.blinds_skipped as f64,
            JokerId::Stencil => {
                let empty = (state.joker_slot_limit as i32 - state.jokers.len() as i32).max(0)
                    + state.jokers.iter().filter(|x| x.id == JokerId::Stencil).count() as i32;
                if empty > 1 {
                    mult *= empty as f64;
                }
            }
            _ => {
                if j.ab.x_mult > 1.0 {
                    mult *= j.ab.x_mult;
                }
            }
        }
        if j.edition == Edition::Polychrome {
            mult *= 1.5;
        }
    }

    let mut total = (chips * mult).floor();
    // 避開 The Ox 歸零現金的牌型（只有在持有現金 >= $15 時給予輕微偏好，若其他牌型過不了仍會選最高分）
    if boss_now == Some(BossBlind::TheOx) && hand_idx == state.ox_hand && state.money >= 15 {
        total *= 0.65;
    }
    (total, hand_idx)
}

/// 引擎 0.7：Boss 規則感知 + 牌型等級與 Joker 感知的 PLAY_BEST 選牌。
/// 保證在有合法牌可出時絕不違反 The Psychic（補滿 5 張）、The Eye（不重複牌型）、The Mouth（鎖定首手牌型），
/// 並依實際估計分數（而非僅基礎牌型階級）挑出最強的一手。
pub fn smart_play_best_mask(state: &EnvState) -> u32 {
    let n = state.hand.len().min(HAND_SIZE);
    if n == 0 {
        return 0;
    }
    let rules = JokerRules::from_jokers(&state.jokers);
    let pr = PokerRules {
        four_fingers: rules.four_fingers,
        shortcut: rules.shortcut,
        smeared: rules.smeared,
    };

    // 收集可見手牌索引
    let mut vis_idx = [0usize; HAND_SIZE];
    let mut vis_val = [0u8; HAND_SIZE];
    let mut m = 0usize;
    for i in 0..n {
        let c = &state.hand[i];
        if c.face_down {
            continue;
        }
        vis_idx[m] = i;
        vis_val[m] = if c.enhancement == Enhancement::Stone {
            15
        } else if c.rank == 1 {
            14
        } else {
            c.rank
        };
        m += 1;
    }
    if m == 0 {
        let fb = best_hand_scoring_mask(&state.hand, &rules) as u32;
        return if fb != 0 { state.apply_forced_selection(fb) } else { state.apply_forced_selection(1) };
    }

    let boss_now = state.active_boss();
    let need_five = boss_now.map(|b| b.requires_five_cards()).unwrap_or(false) && n >= 5;

    // 候選清單：先放原本最佳牌型、加上各點數組牌型（高牌／對子／兩對／三條／四條／葫蘆）與 5 張子集掃描（限 m <= 10 時最多 252 個）
    let mut candidates = [0u32; 32];
    let mut clen = 0usize;
    let mut push_cand = |mut cm: u32| {
        if cm == 0 {
            return;
        }
        cm = state.apply_forced_selection(cm);
        if cm == 0 {
            return;
        }
        // The Psychic：不足 5 張時以點數最低的剩餘牌補滿 5 張（保留強牌在手）
        if need_five && cm.count_ones() < 5 {
            let mut rest = [0usize; HAND_SIZE];
            let mut rlen = 0usize;
            for i in 0..n {
                if ((cm >> i) & 1) == 0 {
                    rest[rlen] = i;
                    rlen += 1;
                }
            }
            rest[..rlen].sort_unstable_by_key(|&i| {
                let c = &state.hand[i];
                let steel_pen = if c.enhancement == Enhancement::Steel { 100u8 } else { 0 };
                let r = if c.rank == 1 { 14 } else { c.rank };
                (steel_pen, r)
            });
            for &i in &rest[..rlen] {
                cm |= 1 << i;
                if cm.count_ones() >= 5 {
                    break;
                }
            }
        }
        if clen < candidates.len() && !candidates[..clen].contains(&cm) {
            candidates[clen] = cm;
            clen += 1;
        }
    };

    // 1. 原本 0.6 最佳牌型
    let base_mask = best_hand_scoring_mask(&state.hand, &rules) as u32;
    push_cand(base_mask);

    // 2. 依點數分組構造各種常見牌型（High Card / Pair / Two Pair / Trips / Full House / Quads）
    let mut by_rank: [Vec<usize>; 14] = core::array::from_fn(|_| Vec::new());
    let mut stone_slots = Vec::new();
    for k in 0..m {
        let i = vis_idx[k];
        let c = &state.hand[i];
        if c.enhancement == Enhancement::Stone {
            stone_slots.push(i);
        } else if (1..=13).contains(&c.rank) {
            by_rank[c.rank as usize].push(i);
        }
    }
    // 依點數強度由高到低：A(1), K(13), Q(12), ..., 2
    let rank_order: [usize; 13] = [1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2];
    // High Card（最高單張）
    for &r in &rank_order {
        if let Some(&i) = by_rank[r].first() {
            push_cand(1u32 << i);
            break;
        }
    }
    // Pair / Two Pair / Three of a Kind / Four of a Kind / Five of a Kind / Full House
    let mut pairs = Vec::new();
    let mut trips = Vec::new();
    for &r in &rank_order {
        let v = &by_rank[r];
        if v.len() >= 2 {
            pairs.push((r, (1u32 << v[0]) | (1u32 << v[1])));
        }
        if v.len() >= 3 {
            trips.push((r, (1u32 << v[0]) | (1u32 << v[1]) | (1u32 << v[2])));
        }
        if v.len() >= 4 {
            push_cand((1u32 << v[0]) | (1u32 << v[1]) | (1u32 << v[2]) | (1u32 << v[3]));
        }
        if v.len() >= 5 {
            push_cand((1u32 << v[0]) | (1u32 << v[1]) | (1u32 << v[2]) | (1u32 << v[3]) | (1u32 << v[4]));
        }
    }
    if let Some(&(_, pm)) = pairs.first() {
        push_cand(pm);
    }
    if pairs.len() >= 2 {
        push_cand(pairs[0].1 | pairs[1].1);
    }
    if let Some(&(tr, tm)) = trips.first() {
        push_cand(tm);
        for &(pr_r, pm) in &pairs {
            if pr_r != tr {
                push_cand(tm | pm);
                break;
            }
        }
    }

    // 3. 僅當手牌在 O(m) 預檢下真的有機會湊成同花或順子時，才列舉 5 張子集（省去 ~75% 無效 C(10,5)=252 掃描）
    let mut best_per_hand = [0u32; 13];
    let mut best_sum_per_hand = [0u32; 13];
    let scan_m = m.min(10);
    let need_n = if rules.four_fingers { 4usize } else { 5usize };
    let mut can_flush_or_straight = false;
    if scan_m >= need_n {
        let mut suit_cnt = [0usize; 4];
        let mut wild_cnt = 0usize;
        let mut rank_bits: u32 = 0;
        for i in 0..scan_m {
            let c = &state.hand[vis_idx[i]];
            if c.enhancement == Enhancement::Stone {
                continue;
            }
            if c.enhancement == Enhancement::Wild {
                wild_cnt += 1;
            } else if (c.suit as usize) < 4 {
                suit_cnt[c.suit as usize] += 1;
            }
            if (1..=13).contains(&c.rank) {
                rank_bits |= 1u32 << c.rank;
                if c.rank == 1 {
                    rank_bits |= 1u32 << 14; // Ace high
                }
            }
        }
        let max_suit = if rules.smeared {
            (suit_cnt[0] + suit_cnt[1]).max(suit_cnt[2] + suit_cnt[3]) + wild_cnt
        } else {
            suit_cnt.into_iter().max().unwrap_or(0) + wild_cnt
        };
        if max_suit >= need_n {
            can_flush_or_straight = true;
        } else if rank_bits.count_ones() as usize >= need_n {
            let win_len = if rules.shortcut { need_n * 2 - 1 } else { need_n };
            let win_mask = (1u32 << win_len) - 1;
            for lo in 1..=(15usize.saturating_sub(win_len).max(1)) {
                if ((rank_bits >> lo) & win_mask).count_ones() as usize >= need_n {
                    can_flush_or_straight = true;
                    break;
                }
            }
        }
    }
    if scan_m >= 4 && can_flush_or_straight {
        let k = scan_m.min(MAX_SELECTED) as u32;
        let mut feats = [CardFeat::INACTIVE; 10];
        for i in 0..scan_m {
            feats[i] = CardFeat::new(&state.hand[vis_idx[i]], &rules);
        }
        let mut buf = [CardFeat::INACTIVE; MAX_SELECTED];
        let mut sub: u32 = (1u32 << k) - 1;
        let limit = 1u32 << scan_m;
        while sub < limit {
            let (mut len, mut sum, mut bits, mut hand_mask) = (0usize, 0u32, sub, 0u32);
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                buf[len] = feats[j];
                sum += vis_val[j] as u32;
                hand_mask |= 1u32 << vis_idx[j];
                len += 1;
                bits &= bits - 1;
            }
            let hid = crate::game::scoring::classify_feats_pub(&buf[..len], &rules).to_index();
            if hid >= HandId::Straight.to_index() && (best_per_hand[hid] == 0 || sum > best_sum_per_hand[hid]) {
                best_per_hand[hid] = hand_mask;
                best_sum_per_hand[hid] = sum;
            }
            sub = next_k_subset(sub);
        }
        for &hm in &best_per_hand[HandId::Straight.to_index()..] {
            if hm != 0 {
                push_cand(hm);
            }
        }
    }

    // 若有未選的 Stone 牌且候選不足 5 張，額外生成一個「附加 Stone 牌」的版本（免費 +50 Chips）
    if !stone_slots.is_empty() {
        drop(push_cand);
        let base_c = clen;
        let mut extras = [0u32; 32];
        let mut elen = 0usize;
        for ci in 0..base_c {
            let mut cm = candidates[ci];
            for &si in &stone_slots {
                if cm.count_ones() >= 5 {
                    break;
                }
                cm |= 1u32 << si;
            }
            if cm != candidates[ci] && elen < extras.len() {
                extras[elen] = cm;
                elen += 1;
            }
        }
        for &cm in &extras[..elen] {
            if clen < candidates.len() && !candidates[..clen].contains(&cm) {
                candidates[clen] = cm;
                clen += 1;
            }
        }
    }

    // 從所有候選中挑出估計分數最高者
    let mut best_mask = 0u32;
    let mut best_score = -1.0f64;
    for &cm in &candidates[..clen] {
        let (sc, _) = estimate_play_score(state, cm, &pr);
        if sc > best_score {
            best_score = sc;
            best_mask = cm;
        }
    }

    if best_mask != 0 {
        best_mask
    } else if base_mask != 0 {
        state.apply_forced_selection(base_mask)
    } else {
        state.apply_forced_selection(1)
    }
}

/// 0.8 智慧棄牌（DISCARD_BEST）：
/// - 優先棄掉 Purple Seal（棄牌送塔羅）
/// - 保護 Steel / Gold / Blue Seal、Baron 的 King、ShootTheMoon 的 Queen
/// - 保留最強對子／三條／四條或 4 張同花聽牌核心，棄掉最多 5 張其餘最低價值雜牌
pub fn smart_discard_best_mask(state: &EnvState) -> u32 {
    let n = state.hand.len().min(HAND_SIZE);
    if n == 0 {
        return 0;
    }
    let has_baron = state.has_joker(JokerId::Baron);
    let has_stm = state.has_joker(JokerId::ShootTheMoon);

    let mut rank_cnt = [0u8; 14];
    let mut suit_cnt = [0u8; 4];
    for i in 0..n {
        let c = &state.hand[i];
        if c.face_down || c.enhancement == Enhancement::Stone {
            continue;
        }
        if (1..=13).contains(&c.rank) {
            rank_cnt[c.rank as usize] += 1;
        }
        if (c.suit as usize) < 4 {
            suit_cnt[c.suit as usize] += 1;
        }
    }
    // 找出是否有 4+ 張同花聽牌
    let mut flush_suit: Option<u8> = None;
    let mut best_sc = 3u8;
    for s in 0..4u8 {
        if suit_cnt[s as usize] > best_sc {
            best_sc = suit_cnt[s as usize];
            flush_suit = Some(s);
        }
    }

    // 給每張牌打「保留價值分」（分數越低越先被棄）
    let mut scored: [(i32, usize); HAND_SIZE] = [(0, 0); HAND_SIZE];
    for i in 0..n {
        let c = &state.hand[i];
        let mut keep: i32 = if c.face_down {
            50
        } else if c.enhancement == Enhancement::Stone {
            80
        } else {
            let r = if c.rank == 1 { 14 } else { c.rank as i32 };
            let rc = if (1..=13).contains(&c.rank) { rank_cnt[c.rank as usize] as i32 } else { 1 };
            let mut k = r;
            if rc >= 2 {
                k += 100 * rc; // 保護對子 / 三條 / 四條
            }
            if flush_suit.map(|fs| fs == c.suit).unwrap_or(false) || c.enhancement == Enhancement::Wild {
                k += 180; // 保護同花聽牌
            }
            if matches!(c.enhancement, Enhancement::Steel | Enhancement::Gold) {
                k += 350; // 保護留在手上的被動加成牌
            }
            if c.seal == crate::game::cards::Seal::Blue {
                k += 320; // 保護藍封（最後留手送星球牌）
            }
            if has_baron && c.rank == 13 {
                k += 300;
            }
            if has_stm && c.rank == 12 {
                k += 250;
            }
            if c.seal == crate::game::cards::Seal::Purple {
                k -= 500; // 紫封：棄牌直接免費送塔羅，最高優先棄掉！
            }
            if c.debuffed {
                k -= 40;
            }
            k
        };
        if state.forced_card_index == Some(i) {
            keep -= 10; // 若 Cerulean Bell 強制選中且屬於低價值牌，可順便棄掉解鎖
        }
        scored[i] = (keep, i);
    }

    scored[..n].sort_unstable_by_key(|&(k, i)| (k, i));

    let mut mask = 0u32;
    let mut cnt = 0usize;
    for &(keep, i) in &scored[..n] {
        if cnt >= MAX_SELECTED {
            break;
        }
        // 只棄掉明顯非核心牌（keep < 100），但至少棄 1 張避免空動作
        if cnt > 0 && keep >= 100 {
            break;
        }
        mask |= 1u32 << i;
        cnt += 1;
    }
    if mask == 0 {
        mask = 1u32 << scored[0].1;
    }
    state.apply_forced_selection(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{BlindType, JokerSlot};

    #[test]
    fn psychic_pads_pair_to_five_cards() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        s.blind_type = Some(BlindType::Boss);
        s.boss_blind = Some(BossBlind::ThePsychic);
        s.hand = vec![
            Card::new(10, 0), Card::new(10, 1),
            Card::new(2, 2), Card::new(4, 3), Card::new(7, 0), Card::new(9, 1),
        ];
        let m = smart_play_best_mask(&s);
        assert_eq!(m.count_ones(), 5, "The Psychic must select 5 cards");
        let pr = PokerRules::default();
        let (sc, _) = estimate_play_score(&s, m, &pr);
        assert!(sc > 0.0, "The Psychic play should score > 0");
    }

    #[test]
    fn mouth_sticks_to_first_hand_type() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        s.blind_type = Some(BlindType::Boss);
        s.boss_blind = Some(BossBlind::TheMouth);
        s.first_hand_type = Some(HandId::Pair.to_index());
        // 手上同時有兩對和對子：The Mouth 鎖定只能出 Pair
        s.hand = vec![
            Card::new(10, 0), Card::new(10, 1),
            Card::new(8, 2), Card::new(8, 3),
            Card::new(2, 0),
        ];
        let m = smart_play_best_mask(&s);
        let played: Vec<Card> = (0..s.hand.len()).filter(|i| ((m >> i) & 1) == 1).map(|i| s.hand[i]).collect();
        let res = evaluate(&played, &PokerRules::default());
        assert_eq!(res.hand, HandId::Pair, "The Mouth must pick Pair, not blocked TwoPair");
    }

    #[test]
    fn eye_skips_already_played_hand_type() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        s.blind_type = Some(BlindType::Boss);
        s.boss_blind = Some(BossBlind::TheEye);
        s.played_hand_types.push(HandId::TwoPair.to_index());
        s.hand = vec![
            Card::new(10, 0), Card::new(10, 1),
            Card::new(8, 2), Card::new(8, 3),
            Card::new(2, 0),
        ];
        let m = smart_play_best_mask(&s);
        let played: Vec<Card> = (0..s.hand.len()).filter(|i| ((m >> i) & 1) == 1).map(|i| s.hand[i]).collect();
        let res = evaluate(&played, &PokerRules::default());
        assert_ne!(res.hand, HandId::TwoPair, "The Eye must skip already-played TwoPair");
        assert_eq!(res.hand, HandId::Pair);
    }

    #[test]
    fn high_level_two_pair_beats_lv1_straight() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        // Two Pair 升到 Lv.10
        for _ in 0..9 {
            s.hand_levels.upgrade(HandId::TwoPair.to_index());
        }
        // 手上同時有 Straight (5-6-7-8-9) 和 Two Pair (8-8-9-9)
        s.hand = vec![
            Card::new(5, 0), Card::new(6, 1), Card::new(7, 2),
            Card::new(8, 3), Card::new(8, 0), Card::new(9, 1), Card::new(9, 2),
        ];
        let m = smart_play_best_mask(&s);
        let played: Vec<Card> = (0..s.hand.len()).filter(|i| ((m >> i) & 1) == 1).map(|i| s.hand[i]).collect();
        let res = evaluate(&played, &PokerRules::default());
        assert_eq!(res.hand, HandId::TwoPair, "Lv.10 TwoPair must outscore Lv.1 Straight");
    }

    #[test]
    fn joker_order_puts_plus_mult_before_xmult_and_blueprint_left_of_xmult() {
        let mut s = EnvState::new(42);
        let mut xj = JokerSlot::new(JokerId::Cavendish);
        xj.ab.x_mult = 3.0;
        let mut pj = JokerSlot::new(JokerId::GreenJoker);
        pj.ab.mult = 25.0;
        let bp = JokerSlot::new(JokerId::Blueprint);
        let dag = JokerSlot::new(JokerId::Ceremonial);
        s.jokers = vec![dag, xj, bp, pj];

        optimize_joker_order(&mut s);
        let ids: Vec<JokerId> = s.jokers.iter().map(|j| j.id).collect();
        assert_eq!(ids, vec![JokerId::GreenJoker, JokerId::Blueprint, JokerId::Cavendish, JokerId::Ceremonial]);
    }

    #[test]
    fn joker_order_respects_amber_acorn_face_down() {
        let mut s = EnvState::new(42);
        let mut xj = JokerSlot::new(JokerId::Cavendish);
        xj.face_down = true;
        let pj = JokerSlot::new(JokerId::GreenJoker);
        s.jokers = vec![xj, pj];

        optimize_joker_order(&mut s);
        assert_eq!(s.jokers[0].id, JokerId::Cavendish, "must not reorder when any joker is face_down");
    }

    #[test]
    fn smart_discard_protects_steel_and_pairs_and_discards_purple_seal() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        let mut steel = Card::new(3, 0);
        steel.enhancement = Enhancement::Steel;
        let mut purple = Card::new(13, 1);
        purple.seal = crate::game::cards::Seal::Purple;
        s.hand = vec![
            Card::new(10, 0), // pair
            Card::new(10, 2), // pair
            steel,            // protected steel
            purple,           // priority discard!
            Card::new(2, 3),  // junk
            Card::new(4, 1),  // junk
        ];
        let m = smart_discard_best_mask(&s);
        assert_eq!((m >> 3) & 1, 1, "must discard Purple Seal");
        assert_eq!((m >> 4) & 1, 1, "must discard junk 2");
        assert_eq!((m >> 5) & 1, 1, "must discard junk 4");
        assert_eq!((m >> 0) & 1, 0, "must keep pair");
        assert_eq!((m >> 1) & 1, 0, "must keep pair");
        assert_eq!((m >> 2) & 1, 0, "must keep steel card");
    }
}
