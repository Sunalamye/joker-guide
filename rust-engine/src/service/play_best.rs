//! 引擎 0.7：Boss 規則感知＋牌型等級／Joker 計分感知的 PLAY_BEST，與合法 Joker 最佳排序。
//!
//! 所有操作皆嚴格對應 Balatro 1.0.1o 的合法玩家操作：
//! - `smart_play_best_mask`：只選取合法的出牌子集（尊重 Cerulean Bell、The Psychic、The Eye、The Mouth）。
//! - `optimize_joker_order`：僅在所有 Joker 皆正面朝上時（尊重 Amber Acorn）將 +Mult 排在 xMult 左側，
//!   並把 Blueprint 放在最強可複製 xMult 左側、Ceremonial 放最右側避免誤吞。

use crate::game::cards::{Card, Edition, Enhancement, Seal};
use crate::game::constants::{HAND_SIZE, MAX_SELECTED};
use crate::game::hand_types::HandId;
use crate::game::joker::JokerId;
use crate::game::jokers::{is_suit, nominal};
use crate::game::poker::{evaluate, PokerRules};
use crate::game::scoring::{best_hand_scoring_mask, CardFeat};
use crate::game::{BossBlind, Consumable, JokerRules, SpectralId, TarotId};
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

/// 0.10：需要動態切換 Blueprint / Brainstorm 複製目標的合法玩家操作時機
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JokerPhase {
    SelectBlind,
    FirstDiscard,
    PlayDna,
    ShopEnd,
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
        JokerId::Triboulet | JokerId::TheIdol => score += 320.0,
        JokerId::Baron | JokerId::Mime | JokerId::HangingChad | JokerId::SockAndBuskin | JokerId::Photograph => {
            score += 260.0;
        }
        JokerId::Bloodstone | JokerId::AncientJoker | JokerId::Cavendish | JokerId::Blackboard | JokerId::Card_Sharp => {
            score += 230.0;
        }
        _ => {}
    }
    score
}

/// 把所有啟用中的 Blueprint / Brainstorm 合法拖曳以複製 `target_i`（Ceremonial 永遠放最右）：
/// - 若持有啟用中的 Brainstorm：將 `target_i` 移至 slot 0，並把所有啟用中的 Blueprint 緊貼在 Brainstorm 左側
///   （讓 Blueprint → Brainstorm → slot 0 鏈式雙重複製，且都在 +Mult 之後觸發！）。
/// - 否則若持有啟用中的 Blueprint：將所有啟用中的 Blueprint 緊貼在 `target_i` 正左側。
fn aim_copiers_at(state: &mut EnvState, target_i: usize) {
    if target_i >= state.jokers.len() {
        return;
    }
    let has_bs = state.jokers.iter().any(|j| j.id == JokerId::Brainstorm && j.is_active());
    let has_bp = state.jokers.iter().any(|j| j.id == JokerId::Blueprint && j.is_active());
    if !has_bs && !has_bp {
        return;
    }

    if has_bs {
        let mut target_slot = None;
        let mut bps = Vec::new();
        let mut bss = Vec::new();
        let mut ceremonials = Vec::new();
        let mut others = Vec::new();
        for (i, j) in state.jokers.drain(..).enumerate() {
            if i == target_i {
                target_slot = Some(j);
            } else if j.id == JokerId::Ceremonial {
                ceremonials.push(j);
            } else if j.id == JokerId::Blueprint && j.is_active() {
                bps.push(j);
            } else if j.id == JokerId::Brainstorm && j.is_active() {
                bss.push(j);
            } else {
                others.push(j);
            }
        }
        let mut out = Vec::with_capacity(1 + others.len() + bps.len() + bss.len() + ceremonials.len());
        if let Some(t) = target_slot {
            out.push(t);
        }
        out.extend(others);
        out.extend(bps);
        out.extend(bss);
        out.extend(ceremonials);
        state.jokers = out;
    } else {
        let mut bps = Vec::new();
        let mut rest = Vec::with_capacity(state.jokers.len());
        let mut new_target_pos = None;
        for (i, j) in state.jokers.drain(..).enumerate() {
            if j.id == JokerId::Blueprint && j.is_active() {
                bps.push(j);
            } else {
                if i == target_i {
                    new_target_pos = Some(rest.len());
                }
                rest.push(j);
            }
        }
        if let Some(pos) = new_target_pos {
            for (k, bp) in bps.into_iter().enumerate() {
                rest.insert(pos + k, bp);
            }
        } else {
            rest.extend(bps);
        }
        state.jokers = rest;
    }
}

/// 合法玩家免費拖曳排序 Joker（+Chips/+Mult 在左、Polychrome +Mult 在中、×Mult 在右、Ceremonial 最右；
/// 0.10：同時支援 Brainstorm 移目標至 slot 0 與 Blueprint+Brainstorm 鏈式複製）。
/// 若有任一張 Joker 面朝下（Amber Acorn），完全不動。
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

    let has_copier = state
        .jokers
        .iter()
        .any(|j| j.is_active() && matches!(j.id, JokerId::Blueprint | JokerId::Brainstorm));
    if has_copier {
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
            aim_copiers_at(state, target_i);
        }
    }
}

/// 0.10：合法的非出牌／特定階段 Blueprint & Brainstorm 站位切換（只在 `smart_consumable_target` 開啟且全正面朝上時作用）：
/// - `SelectBlind`：把 Ceremonial 移至最右防誤吞，並優先複製 Burglar > RiffRaff(有空位) > Cartomancer(有空位) > MarbleJoker
/// - `FirstDiscard`：優先複製 BurntJoker（第一次棄牌升級兩次以上）
/// - `PlayDna`：第一手打單張時複製 DNA（一次複製多張紅封鋼鐵 K！）
/// - `ShopEnd`：離開商店時複製 Perkeo（有消耗品時一次生成多張負片消耗品！）
pub fn optimize_joker_order_for_phase(state: &mut EnvState, phase: JokerPhase) {
    let n = state.jokers.len();
    if !state.smart_consumable_target || n <= 1 || state.jokers.iter().any(|j| j.face_down) {
        return;
    }
    // 進盲注前永遠先把 Ceremonial 移到最右側，避免誤吞剛買的新 Joker
    if phase == JokerPhase::SelectBlind && state.jokers.iter().any(|j| j.id == JokerId::Ceremonial) {
        let mut cers = Vec::new();
        let mut rest = Vec::with_capacity(n);
        for j in state.jokers.drain(..) {
            if j.id == JokerId::Ceremonial {
                cers.push(j);
            } else {
                rest.push(j);
            }
        }
        rest.extend(cers);
        state.jokers = rest;
    }

    let has_copier = state
        .jokers
        .iter()
        .any(|j| j.is_active() && matches!(j.id, JokerId::Blueprint | JokerId::Brainstorm));
    if !has_copier {
        return;
    }

    let find_active = |state: &EnvState, id: JokerId| -> Option<usize> {
        state.jokers.iter().position(|j| j.is_active() && j.id == id)
    };

    let target = match phase {
        JokerPhase::SelectBlind => {
            let has_joker_room = state.jokers.len() < state.effective_joker_slot_limit();
            let has_cons_room = !state.consumables.is_full();
            find_active(state, JokerId::Burglar)
                .or_else(|| if has_joker_room { find_active(state, JokerId::RiffRaff) } else { None })
                .or_else(|| if has_cons_room { find_active(state, JokerId::Cartomancer) } else { None })
                .or_else(|| find_active(state, JokerId::MarbleJoker))
        }
        JokerPhase::FirstDiscard => {
            if state.discards_used_this_blind == 0 {
                find_active(state, JokerId::BurntJoker)
            } else {
                None
            }
        }
        JokerPhase::PlayDna => {
            if state.hands_played_this_blind == 0 && state.plays_left > 1 {
                find_active(state, JokerId::DNA)
            } else {
                None
            }
        }
        JokerPhase::ShopEnd => {
            if !state.consumables.items().is_empty() {
                find_active(state, JokerId::Perkeo)
            } else {
                None
            }
        }
    };

    if let Some(ti) = target {
        aim_copiers_at(state, ti);
    }
}

/// 0.10：出牌前合法免費拖曳手牌排序（不改動 `mask` 位元，原地對「出牌集合」與「留手集合」分別排序）：
/// - 出牌區：
///   1. 持有 Photograph / HangingChad 時，把最強計分人頭牌（或最強計分牌）放到最左側第 1 張；
///   2. 其餘計分牌將 `+Chips / +Mult` 放左側、`Glass / Polychrome / Triboulet / Bloodstone` 等 `×Mult` 放右側。
/// - 留手區：
///   - 將 `ShootTheMoon` Q 與 `RaisedFist` 等 `+Mult` 牌放左側、`Steel / Baron K` 等 `×Mult` 放右側。
/// 若任一張手牌面朝下，完全不改動。
pub fn optimize_hand_order_for_mask(state: &mut EnvState, mask: u32) -> u32 {
    let n = state.hand.len().min(HAND_SIZE);
    if n <= 1 || mask == 0 || state.hand.iter().any(|c| c.face_down) {
        return mask;
    }

    let mut played_slots = Vec::with_capacity(MAX_SELECTED);
    let mut held_slots = Vec::with_capacity(HAND_SIZE);
    for i in 0..n {
        if ((mask >> i) & 1) == 1 {
            played_slots.push(i);
        } else {
            held_slots.push(i);
        }
    }

    let has_photo = state.has_joker(JokerId::Photograph);
    let has_chad = state.has_joker(JokerId::HangingChad);
    let has_trib = state.has_joker(JokerId::Triboulet);
    let has_blood = state.has_joker(JokerId::Bloodstone);
    let pareidolia = state.has_joker(JokerId::Pareidolia);
    let smeared = state.has_joker(JokerId::Smeared);
    let has_baron = state.has_joker(JokerId::Baron);
    let has_shoot = state.has_joker(JokerId::ShootTheMoon);
    let has_raised = state.has_joker(JokerId::RaisedFist);

    // 1. 計算出牌區最佳順序
    let mut played_order = played_slots.clone();
    if played_order.len() > 1 {
        let rules = JokerRules::from_jokers(&state.jokers);
        let pr = PokerRules {
            four_fingers: rules.four_fingers,
            shortcut: rules.shortcut,
            smeared: rules.smeared,
        };
        let played_cards: Vec<Card> = played_order.iter().map(|&i| state.hand[i]).collect();
        let res = evaluate(&played_cards, &pr);
        let splash = state.has_joker(JokerId::Splash);
        let mut is_scoring = [false; MAX_SELECTED];
        for pos in 0..played_cards.len().min(MAX_SELECTED) {
            if splash || played_cards[pos].enhancement == Enhancement::Stone {
                is_scoring[pos] = true;
            }
        }
        if !splash {
            for &si in &res.scoring {
                if si < played_cards.len().min(MAX_SELECTED) {
                    is_scoring[si] = true;
                }
            }
        }

        // 若持有 Photograph / HangingChad，挑出最強計分牌放在第 0 格
        let mut start_rest = 0usize;
        if has_photo || has_chad {
            let mut best_pos: Option<usize> = None;
            let mut best_key: (u8, u8, u8, u8, u8, u8, u8) = (0, 0, 0, 0, 0, 0, 0);
            for (pos, &hi) in played_order.iter().enumerate() {
                if !is_scoring[pos] {
                    continue;
                }
                let c = &state.hand[hi];
                if c.debuffed {
                    continue;
                }
                let is_face = pareidolia || matches!(c.rank, 11..=13);
                let face_prio = if has_photo && is_face { 2 } else if is_face { 1 } else { 0 };
                let glass_p = u8::from(c.enhancement == Enhancement::Glass);
                let poly_p = u8::from(c.edition == Edition::Polychrome);
                let red_p = u8::from(c.seal == Seal::Red);
                let trib_p = u8::from(has_trib && matches!(c.rank, 12 | 13));
                let blood_p = u8::from(has_blood && is_suit(c, 2, smeared));
                let r_val = if c.rank == 1 { 14 } else { c.rank };
                let key = (face_prio, glass_p + poly_p + trib_p, red_p, blood_p, u8::from(c.enhancement == Enhancement::Mult), u8::from(c.edition == Edition::Holographic), r_val);
                if best_pos.is_none() || key > best_key {
                    best_key = key;
                    best_pos = Some(pos);
                }
            }
            if let Some(bp) = best_pos {
                if bp > 0 {
                    let chosen = played_order.remove(bp);
                    played_order.insert(0, chosen);
                }
                start_rest = 1;
            }
        }

        // 其餘牌：純加分牌（+Chips/+Mult）在左，×Mult 牌（Glass/Polychrome/Triboulet/Bloodstone）在右
        if played_order.len() > start_rest + 1 {
            played_order[start_rest..].sort_by_key(|&hi| {
                let c = &state.hand[hi];
                let is_xmult = !c.debuffed
                    && (c.enhancement == Enhancement::Glass
                        || c.edition == Edition::Polychrome
                        || (has_trib && matches!(c.rank, 12 | 13))
                        || (has_blood && is_suit(c, 2, smeared)));
                u8::from(is_xmult)
            });
        }
    }

    // 2. 計算留手區最佳順序（+Mult 在左、Steel/Baron ×Mult 在右）
    let mut held_order = held_slots.clone();
    if held_order.len() > 1
        && (has_baron
            || has_shoot
            || has_raised
            || held_order.iter().any(|&i| state.hand[i].enhancement == Enhancement::Steel))
    {
        held_order.sort_by_key(|&hi| {
            let c = &state.hand[hi];
            let is_xmult = !c.debuffed && (c.enhancement == Enhancement::Steel || (has_baron && c.rank == 13));
            u8::from(is_xmult)
        });
    }

    if played_order == played_slots && held_order == held_slots {
        return mask;
    }

    let snapshot = state.hand.clone();
    for (&dst, &src) in played_slots.iter().zip(played_order.iter()) {
        state.hand[dst] = snapshot[src];
    }
    for (&dst, &src) in held_slots.iter().zip(held_order.iter()) {
        state.hand[dst] = snapshot[src];
    }
    mask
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
    let has_trib = state.has_joker(JokerId::Triboulet);
    let has_sock = state.has_joker(JokerId::SockAndBuskin);
    let has_hack = state.has_joker(JokerId::Hack);
    let has_dusk = state.has_joker(JokerId::DuskJoker) && state.plays_left == 1;
    let has_blood = state.has_joker(JokerId::Bloodstone);
    let pareidolia = state.has_joker(JokerId::Pareidolia);
    let smeared = pr.smeared;
    let mut first_scoring = true;
    let mut first_face_done = false;
    let mut has_scoring_face = false;

    // 0.10：若有 Photograph + HangingChad，出牌前合法排序會把最強人頭牌放到計分最左格
    let mut chad_used = false;
    let photo_chad_has_face = has_photo
        && has_chad
        && (0..plen).any(|i| {
            is_scoring[i]
                && !played[i].debuffed
                && (pareidolia || matches!(played[i].rank, 11..=13))
        });

    for i in 0..plen {
        if !is_scoring[i] {
            continue;
        }
        let c = &played[i];
        let is_face = pareidolia || matches!(c.rank, 11..=13);
        if is_face {
            has_scoring_face = true;
        }
        if c.debuffed {
            first_scoring = false;
            continue;
        }
        let is_first_face = is_face && !first_face_done;
        if is_first_face {
            first_face_done = true;
        }
        let mut reps = 1usize;
        if c.seal == Seal::Red {
            reps += 1;
        }
        if has_chad && !chad_used && (if photo_chad_has_face { is_first_face } else { first_scoring }) {
            reps += 2;
            chad_used = true;
        }
        if is_face && has_sock {
            reps += 1;
        }
        if has_hack && matches!(c.rank, 2..=5) {
            reps += 1;
        }
        if has_dusk {
            reps += 1;
        }
        first_scoring = false;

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
                if has_photo && is_first_face {
                    mult *= 2.0;
                }
            }
            if has_trib && matches!(c.rank, 12 | 13) {
                mult *= 2.0;
            }
            if has_blood && is_suit(c, 2, smeared) {
                mult *= 1.25; // 50% ×1.5 期望（紅心 = suit 2）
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
        // Balatro Blackboard：全手留牌必須是黑桃 (0) 或梅花 (3)（Wild/Smeared 透過 is_suit 判定）
        if !is_suit(c, 0, smeared) && !is_suit(c, 3, smeared) {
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

    // 0.10：預先檢查 RideTheBus / Obelisk 是否會被這手重置
    let mut resets_bus = false;
    let mut resets_obelisk = false;
    let me_played_after = state.hand_type_counts.get(hand_idx).copied().unwrap_or(0) + 1;
    let obelisk_would_reset = !(0..13)
        .filter(|&h| h != hand_idx && h != 9)
        .any(|h| state.hand_type_counts[h] >= me_played_after);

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
        // 累積型數值（RideTheBus 打人頭牌會先歸零！）
        if j.ab.chips > 0.0 {
            chips += j.ab.chips;
        }
        if j.id == JokerId::RideTheBus {
            if has_scoring_face {
                if j.ab.mult >= 4.0 {
                    resets_bus = true;
                }
            } else {
                mult += j.ab.mult + 1.0;
            }
        } else if j.ab.mult > 0.0 {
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
            JokerId::Obelisk => {
                if obelisk_would_reset {
                    if j.ab.x_mult >= 1.4 {
                        resets_obelisk = true;
                    }
                } else {
                    mult *= (j.ab.x_mult + 0.2).max(1.0);
                }
            }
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

    let mut total = if state.deck_type.uses_plasma_scoring() {
        let avg = ((chips + mult) * 0.5).floor();
        (avg * avg).floor()
    } else {
        (chips * mult).floor()
    };
    let remaining = (state.required_score() - state.score).max(0.0);
    // 避開 The Ox 歸零現金的牌型（只有在持有現金 >= $15 時給予輕微偏好，若其他牌型過不了仍會選最高分）
    if boss_now == Some(BossBlind::TheOx) && hand_idx == state.ox_hand && state.money >= 15 {
        total *= 0.65;
    }
    // 0.10：保護養成中的 RideTheBus（非最後一手或非唯一必殺時避免打人頭牌歸零）
    if resets_bus && (state.plays_left > 1 || total < remaining) {
        total *= 0.45;
    }
    // 0.10：保護養成中的 Obelisk（避免打最常打牌型歸 1）
    if resets_obelisk && (state.plays_left > 1 || total < remaining) {
        total *= 0.50;
    }
    // 0.10：The Tooth（每張牌 -$1）：在已達標或分數接近時偏好少出不必要墊牌
    if boss_now == Some(BossBlind::TheTooth) && plen > 1 && total >= remaining {
        total *= 1.0 - 0.02 * (plen - 1) as f64;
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
    // High Card（最高單張；若持有 Baron / Steel 亦額外生成「最低非鋼鐵非 K 單張」，保留高倍牌在手上！）
    for &r in &rank_order {
        if let Some(&i) = by_rank[r].first() {
            push_cand(1u32 << i);
            break;
        }
    }
    let has_baron = state.has_joker(JokerId::Baron);
    let mut low_sac: Option<(u8, usize)> = None;
    for k in 0..m {
        let i = vis_idx[k];
        let c = &state.hand[i];
        let pen = if c.enhancement == Enhancement::Steel || (has_baron && c.rank == 13) { 100u8 } else { 0 };
        let r = if c.rank == 1 { 14 } else { c.rank };
        let key = pen + r;
        if low_sac.map_or(true, |(bk, _)| key < bk) {
            low_sac = Some((key, i));
        }
    }
    if let Some((_, li)) = low_sac {
        push_cand(1u32 << li);
    }
    // 0.10：RideTheBus 養成中時，額外生成「無臉牌安全候選」（最高非人頭單張與最高非人頭對子）
    let protect_bus = state
        .jokers
        .iter()
        .any(|j| j.is_active() && j.id == JokerId::RideTheBus && j.ab.mult >= 4.0)
        && !state.has_joker(JokerId::Pareidolia);
    if protect_bus {
        for &r in &[1usize, 10, 9, 8, 7, 6, 5, 4, 3, 2] {
            if let Some(&i) = by_rank[r].first() {
                push_cand(1u32 << i);
                if by_rank[r].len() >= 2 {
                    push_cand((1u32 << by_rank[r][0]) | (1u32 << by_rank[r][1]));
                }
                break;
            }
        }
    }
    // 0.10：Blackboard 出紅牌清空留手候選（若手上紅心/方塊只有 1..=5 張，打出全部紅牌可立刻觸發 ×3！）
    if state.has_joker(JokerId::Blackboard) {
        let mut red_mask = 0u32;
        let mut red_cnt = 0usize;
        for k in 0..m {
            let i = vis_idx[k];
            let c = &state.hand[i];
            if !is_suit(c, 0, pr.smeared) && !is_suit(c, 3, pr.smeared) {
                red_mask |= 1u32 << i;
                red_cnt += 1;
            }
        }
        if (1..=MAX_SELECTED).contains(&red_cnt) {
            push_cand(red_mask);
        }
    }
    // 0.10：DNA 第一手單張複製候選（還有 >= 2 手且非 The Psychic 時，把最有牌組價值的強化/紅封/人頭牌放入候選）
    let mut dna_clone_mask: Option<u32> = None;
    if state.has_joker(JokerId::DNA)
        && state.hands_played_this_blind == 0
        && state.plays_left > 1
        && !need_five
        && boss_now != Some(BossBlind::TheEye)
        && boss_now != Some(BossBlind::TheMouth)
    {
        let has_trib = state.has_joker(JokerId::Triboulet);
        let mut best_dna: Option<(i32, usize)> = None;
        for k in 0..m {
            let i = vis_idx[k];
            let c = &state.hand[i];
            let v = card_deck_value(c, has_baron, has_trib);
            if best_dna.map_or(true, |(bv, _)| v > bv) {
                best_dna = Some((v, i));
            }
        }
        if let Some((v, di)) = best_dna {
            if v >= 120 {
                let dm = state.apply_forced_selection(1u32 << di);
                if dm.count_ones() == 1 {
                    push_cand(dm);
                    dna_clone_mask = Some(dm);
                }
            }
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

    // 0.10：DNA 第一手複製高價值核心牌（前提：還有 >= 2 手，且即使扣掉第 1 手仍有機會過關）
    if let Some(dm) = dna_clone_mask {
        let (dna_sc, _) = estimate_play_score(state, dm, &pr);
        let rem = (state.required_score() - state.score).max(1.0);
        // 若這張高價值牌值得複製，且剩下手數 (plays_left - 1) 依目前戰力足夠過關，則優先執行 DNA 複製！
        let can_still_clear = best_score * (state.plays_left - 1) as f64 >= rem * 0.85 || dna_sc >= rem;
        if can_still_clear {
            best_mask = dm;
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
    let has_blackboard = state.has_joker(JokerId::Blackboard);
    let smeared = state.has_joker(JokerId::Smeared);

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
            if has_blackboard && !is_suit(c, 0, smeared) && !is_suit(c, 3, smeared) {
                k -= 240; // Blackboard：優先棄掉紅心／方塊以觸發留手全黑 ×3！
            }
            if c.seal == crate::game::cards::Seal::Purple {
                k -= 500; // 紫封：棄牌直接免費送塔羅，最高優先棄掉！
            }
            if c.debuffed {
                k -= 40;
            }
            k
        };
        if c.forced {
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
    state.apply_forced_selection(mask)
}

/// 單張手牌的長期保留／複製價值分（給 0.9 智慧 Tarot / Spectral 自動選目標用）
fn card_deck_value(c: &Card, has_baron: bool, has_trib: bool) -> i32 {
    if c.face_down {
        return 0;
    }
    let mut v: i32 = if c.rank == 1 { 14 } else { c.rank as i32 };
    if c.rank == 13 && (has_baron || has_trib) {
        v += 120;
    } else if c.rank == 12 && has_trib {
        v += 100;
    } else if c.rank == 13 {
        v += 20; // 無盡模式偏愛保留／打造 K（Baron / Triboulet 潛力）
    }
    match c.enhancement {
        Enhancement::Steel => v += 220,
        Enhancement::Glass => v += 200,
        Enhancement::Gold => v += 90,
        Enhancement::Lucky => v += 70,
        Enhancement::Mult | Enhancement::Bonus | Enhancement::Wild => v += 40,
        Enhancement::Stone => v += 25,
        Enhancement::None => {}
    }
    match c.edition {
        Edition::Polychrome => v += 260,
        Edition::Holographic => v += 120,
        Edition::Foil => v += 80,
        Edition::Base | Edition::Negative => {}
    }
    match c.seal {
        Seal::Red => v += 280,
        Seal::Blue => v += 160,
        Seal::Gold => v += 100,
        Seal::Purple => v += 60,
        Seal::None => {}
    }
    v
}

/// 0.9 智慧消耗品選牌（當 `smart_consumable_target == true` 且 `selected_mask == 0` 時呼叫）：
/// 嚴格模擬合法玩家操作（含 Death 使用前自由拖曳左右手牌），為手牌目標型 Tarot / Spectral 挑出最佳目標。
pub fn prepare_smart_consumable_selection(state: &mut EnvState, c: &Consumable) {
    let n = state.hand.len().min(HAND_SIZE);
    if n == 0 {
        return;
    }
    let has_baron = state.has_joker(JokerId::Baron);
    let has_trib = state.has_joker(JokerId::Triboulet);

    let pick_top = |state: &EnvState, k: usize, score_fn: &dyn Fn(&Card) -> i32| -> u32 {
        let mut arr: Vec<(i32, usize)> = (0..n).map(|i| (score_fn(&state.hand[i]), i)).collect();
        arr.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut m = 0u32;
        for &(_, idx) in arr.iter().take(k) {
            m |= 1u32 << idx;
        }
        m
    };

    match c {
        Consumable::Tarot(t) => match t {
            TarotId::Death => {
                if n < 2 {
                    return;
                }
                let mut arr: Vec<(i32, usize)> = (0..n)
                    .map(|i| (card_deck_value(&state.hand[i], has_baron, has_trib), i))
                    .collect();
                arr.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                let worst = arr[0].1;
                let best = arr[n - 1].1;
                if worst == best {
                    return;
                }
                // 遊戲中 Death 把左牌變成右牌，玩家可自由拖曳手牌位置：若 best 在 worst 左側，先交換兩張牌
                if best < worst {
                    state.hand.swap(best, worst);
                    state.selected_mask = (1u32 << best) | (1u32 << worst);
                } else {
                    state.selected_mask = (1u32 << worst) | (1u32 << best);
                }
            }
            TarotId::TheHangedMan => {
                // 刪掉 2 張最低價值的非強化雜牌（牌組瘦身）
                state.selected_mask = pick_top(state, 2, &|card| -card_deck_value(card, has_baron, has_trib));
            }
            TarotId::Strength => {
                // 優先把 Q(12)→K(13)、J(11)→Q(12)、10→J
                state.selected_mask = pick_top(state, 2, &|card| {
                    let base = match card.rank {
                        12 => 500, // Q → K!
                        11 => 350, // J → Q!
                        10 => 200,
                        13 => -100, // 不要把 K 變 A（會失去 Baron/Triboulet）
                        _ => card.rank as i32,
                    };
                    base + if card.seal == Seal::Red { 100 } else { 0 }
                });
            }
            TarotId::TheChariot => {
                // Steel：優先給 K / 紅封牌 / 未強化高牌
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut s = if card.rank == 13 { 400 } else { card.rank as i32 * 10 };
                    if card.seal == Seal::Red { s += 300; }
                    if card.enhancement == Enhancement::None { s += 200; }
                    if card.enhancement == Enhancement::Steel { s -= 500; }
                    s
                });
            }
            TarotId::Justice => {
                // Glass：優先給 K / Q / A / 紅封且未強化牌
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut s = match card.rank {
                        13 => 380,
                        12 => 360,
                        1 => 300,
                        11 => 280,
                        _ => card.rank as i32 * 10,
                    };
                    if card.seal == Seal::Red { s += 250; }
                    if card.enhancement == Enhancement::None { s += 200; }
                    if matches!(card.enhancement, Enhancement::Steel | Enhancement::Glass) { s -= 500; }
                    s
                });
            }
            TarotId::TheDevil => {
                // Gold：給非 Steel / 非 Glass 的低牌（留手賺錢）
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut s = if card.enhancement == Enhancement::None { 300 } else { -200 };
                    if card.rank == 13 { s -= 50; }
                    s - card.rank as i32
                });
            }
            TarotId::TheTower => {
                // Stone：給最低未強化非人頭雜牌
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut s = if card.enhancement == Enhancement::None { 300 } else { -300 };
                    if matches!(card.rank, 1 | 11..=13) { s -= 200; }
                    s - card.rank as i32
                });
            }
            TarotId::TheMagician | TarotId::TheEmpress | TarotId::TheHierophant => {
                state.selected_mask = pick_top(state, 2, &|card| {
                    let mut s = if card.rank == 1 { 140 } else { card.rank as i32 * 10 };
                    if card.enhancement == Enhancement::None { s += 250; }
                    if matches!(card.enhancement, Enhancement::Steel | Enhancement::Glass) { s -= 500; }
                    s
                });
            }
            TarotId::TheLovers => {
                state.selected_mask = pick_top(state, 1, &|card| {
                    let s = if card.enhancement == Enhancement::None { 250 } else { -250 };
                    s + if card.rank == 1 { 14 } else { card.rank as i32 }
                });
            }
            TarotId::TheStar | TarotId::TheMoon | TarotId::TheSun | TarotId::TheWorld => {
                let target_suit = match t {
                    TarotId::TheStar => 1u8,
                    TarotId::TheMoon => 3u8,
                    TarotId::TheSun => 2u8,
                    _ => 0u8,
                };
                state.selected_mask = pick_top(state, 3, &|card| {
                    let s = if card.suit != target_suit { 400 } else { -400 };
                    s + if card.rank == 1 { 14 } else { card.rank as i32 }
                });
            }
            _ => {}
        },
        Consumable::Spectral(s) => match s {
            SpectralId::DejaVu => {
                // Red Seal：優先給 Steel/Glass K，其次 K/Q/A
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut sc = card_deck_value(card, has_baron, has_trib);
                    if card.rank == 13 { sc += 250; }
                    if card.seal != Seal::None { sc -= 600; }
                    sc
                });
            }
            SpectralId::Cryptid => {
                // ×2 Copy：直接複製最強的一張牌（例如紅封鋼鐵 K！）
                state.selected_mask = pick_top(state, 1, &|card| card_deck_value(card, has_baron, has_trib));
            }
            SpectralId::Trance => {
                // Blue Seal：優先無封低牌（留手穩定生星球牌）
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut sc = if card.seal == Seal::None { 400 } else { -500 };
                    if card.rank == 13 && has_baron { sc += 100; }
                    sc - card.rank as i32
                });
            }
            SpectralId::Medium => {
                // Purple Seal：優先無封低雜牌（給 DISCARD_BEST 棄掉生免費塔羅）
                state.selected_mask = pick_top(state, 1, &|card| {
                    let mut sc = if card.seal == Seal::None { 400 } else { -500 };
                    if matches!(card.enhancement, Enhancement::Steel | Enhancement::Glass) { sc -= 400; }
                    sc - card.rank as i32 * 5
                });
            }
            SpectralId::Talisman => {
                state.selected_mask = pick_top(state, 1, &|card| {
                    let sc = if card.seal == Seal::None { 400 } else { -500 };
                    sc + if card.rank == 1 { 14 } else { card.rank as i32 }
                });
            }
            SpectralId::Aura => {
                state.selected_mask = pick_top(state, 1, &|card| {
                    if card.edition != Edition::Base {
                        -10_000
                    } else {
                        card_deck_value(card, has_baron, has_trib)
                    }
                });
            }
            _ => {}
        },
        Consumable::Planet(_) => {}
    }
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

    #[test]
    fn smart_death_copies_red_seal_steel_king_onto_junk_card() {
        let mut s = EnvState::new(42);
        s.stage = crate::game::Stage::Blind;
        s.smart_consumable_target = true;
        let mut king = Card::new(13, 0);
        king.enhancement = Enhancement::Steel;
        king.seal = Seal::Red;
        // Put the Steel King at index 0 (left of junk card at index 2) to verify legal swap!
        s.hand = vec![king, Card::new(8, 1), Card::new(2, 3)];
        s.consumables.add(Consumable::Tarot(TarotId::Death));
        crate::service::step::execute_step_logic(&mut s, crate::game::ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
        let steel_kings = s.hand.iter().filter(|c| c.rank == 13 && c.enhancement == Enhancement::Steel && c.seal == Seal::Red).count();
        assert_eq!(steel_kings, 2, "Death must duplicate Red-Seal Steel King onto lowest junk card");
    }
}
