//! Observation 構建（0.3 版）
//!
//! 版面在 `game::obs_schema::SCHEMA`（單一來源）。這裡只照表的順序寫出每個欄位：
//! `write_compact_observation` 寫緊湊觀測（Id 欄位寫 id+1），`observation_from_state` 再把 Id 展開成 one-hot。
//! 兩者由同一個寫入器產生，所以永遠一致。

use crate::proto::Tensor;

use super::scoring::build_selected_hand;
use super::state::{EnvState, PackCard};
use crate::game::obs_schema::{Kind, COMPACT_RAW, COMPACT_SIZE, FULL_SIZE, SCHEMA};
use crate::game::shop::ShopCard;
use crate::game::{
    card_index, score_hand, Card, Consumable, Edition, HandId, JokerSlot, Stage, BOSS_BLIND_COUNT,
    CONSUMABLE_SLOT_COUNT, DISCARDS_PER_BLIND, HAND_SIZE, HAND_TYPE_COUNT, JOKER_SLOTS, MAX_STEPS,
    OBS_SIZE, PACK_SLOTS, PLAYS_PER_BLIND, SCALAR_COUNT, SHOP_JOKER_COUNT, SHOP_PACK_COUNT, SHOP_VOUCHER_COUNT,
    TAG_FEATURES, VOUCHER_FEATURES,
};

pub const COMPACT_OBS_SIZE: usize = COMPACT_SIZE;

/// 依 SCHEMA 順序寫欄位的游標：Dense 欄位一次寫 width 個數，Id 欄位寫一個 id（None = 0）
struct W<'a> {
    out: &'a mut [f32],
    o: usize,
    /// 目前寫到 SCHEMA 的第幾個欄位：只在 debug build 用來檢查寫入順序與寬度
    #[cfg(debug_assertions)]
    f: usize,
}

impl<'a> W<'a> {
    fn new(out: &'a mut [f32]) -> Self {
        Self {
            out,
            o: 0,
            #[cfg(debug_assertions)]
            f: 0,
        }
    }
    fn dense(&mut self, vals: &[f32]) {
        #[cfg(debug_assertions)]
        {
            let fld = &SCHEMA[self.f];
            assert!(fld.kind == Kind::Dense && fld.width == vals.len(), "{} {}", fld.name, vals.len());
            self.f += 1;
        }
        self.out[self.o..self.o + vals.len()].copy_from_slice(vals);
        self.o += vals.len();
    }
    fn id(&mut self, v: Option<usize>) {
        #[cfg(debug_assertions)]
        {
            // id 都來自列舉（點數、花色、Joker…），一定小於欄位寬度；寬度與列舉大小由測試鎖住
            let fld = &SCHEMA[self.f];
            assert!(fld.kind == Kind::Id && v.is_none_or(|i| i < fld.width), "{} id {v:?}", fld.name);
            self.f += 1;
        }
        self.out[self.o] = v.map_or(0.0, |i| (i + 1) as f32);
        self.o += 1;
    }
    /// 一張撲克牌：rank、suit（Id）+ 強化 / 封印 / 版本 / 面朝下 / 被 debuff / 被強制選取（6 個數）。
    /// 面朝下的牌看不到內容，只知道面朝下
    fn card(&mut self, c: Option<&Card>) {
        match c {
            Some(c) if c.face_down => {
                self.id(None);
                self.id(None);
                self.dense(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            }
            Some(c) => {
                self.id((1..=13).contains(&c.rank).then(|| (c.rank - 1) as usize));
                self.id((c.suit < 4).then(|| c.suit as usize));
                self.dense(&[
                    c.enhancement.to_int() as f32 / 8.0,
                    c.seal.to_int() as f32 / 4.0,
                    c.edition.to_int() as f32 / 4.0,
                    0.0,
                    if c.debuffed { 1.0 } else { 0.0 },
                    if c.forced { 1.0 } else { 0.0 },
                ]);
            }
            None => {
                self.id(None);
                self.id(None);
                self.dense(&[0.0; 6]);
            }
        }
    }
}

fn b(v: bool) -> f32 {
    if v {
        1.0
    } else {
        0.0
    }
}

/// Joker 的貼紙與版本：foil、holo、poly、negative、eternal、perishable（剩餘回合 / 5）、rental
fn joker_marks(j: &JokerSlot) -> [f32; 7] {
    [
        b(j.edition == Edition::Foil),
        b(j.edition == Edition::Holographic),
        b(j.edition == Edition::Polychrome),
        b(j.is_negative),
        b(j.is_eternal),
        if j.is_perishable { j.perishable_rounds.max(0) as f32 / 5.0 } else { 0.0 },
        b(j.is_rental),
    ]
}

/// 牌型 → 觀測編號（跳過第 9 格 Royal Flush）
fn obs_hand_type(h: HandId) -> usize {
    let i = h.to_index();
    if i >= 9 {
        (i - 1).max(8)
    } else {
        i
    }
}

fn write_scalars(state: &EnvState, out: &mut [f32; SCALAR_COUNT]) {
    let mut k = 0usize;
    let mut push = |v: f32| {
        out[k] = v;
        k += 1;
    };
    let required = state.required_score().max(1.0);
    push(if required.is_finite() { (state.score / required) as f32 } else { 0.0 }); // 0: 分數進度
    push(state.ante_num() as f32 / 8.0); // 1: Ante（遊戲的 Ante 數字）
    push(state.blind_type.map(|b| b.to_int()).unwrap_or(-1) as f32 / 2.0); // 2: Blind 類型
    push(
        match state.stage {
            Stage::PreBlind => 0.0,
            Stage::Blind => 1.0,
            Stage::PostBlind => 2.0,
            Stage::Shop => 3.0,
            Stage::End(_) => 4.0,
        } / 4.0,
    ); // 3: 遊戲階段
    push(state.plays_left as f32 / PLAYS_PER_BLIND as f32); // 4
    push(state.discards_left as f32 / DISCARDS_PER_BLIND as f32); // 5
    push(state.money as f32 / 100.0); // 6
    push(state.reward as f32 / 20.0); // 7
    push(state.deck.len() as f32 / 52.0); // 8
    push(state.jokers.len() as f32 / state.effective_joker_slot_limit().max(1) as f32); // 9: Joker 使用率
    push(state.round as f32 / 24.0); // 10
    push(state.episode_step as f32 / MAX_STEPS as f32); // 11
    push(state.visible_boss().map(|b| b.to_int() as f32 / BOSS_BLIND_COUNT as f32).unwrap_or(-0.1)); // 12
    push(state.consumables.used() as f32 / state.consumables.capacity.max(1) as f32); // 13: 消耗品使用率
    push(state.voucher_effects.owned.len() as f32 / VOUCHER_FEATURES as f32); // 14
    for h in 0..HAND_TYPE_COUNT {
        push(state.hand_levels.get(h) as f32 / 10.0); // 15-27（第 24 格是 Royal Flush，永遠 0.1）
    }
    push(state.tags.iter().filter(|t| !t.used).count() as f32 / 10.0); // 28: 還沒用的 Tag
    push(b(state.endless_mode)); // 29
    push(state.endless_ante as f32 / 10.0); // 30
    push(state.current_reroll_cost() as f32 / 20.0); // 31
    push(state.open_pack.as_ref().map(|p| p.choose_left as f32 / 2.0).unwrap_or(0.0)); // 32: 卡包還能選幾張
    push(b(super::step::can_reroll_boss(state))); // 33: 能否重抽 Boss
    debug_assert_eq!(k, SCALAR_COUNT);
}

/// 卡包 / 商店裡一張牌的三種身分（Joker、消耗品、撲克牌）
fn write_item(w: &mut W, joker: Option<&JokerSlot>, cons: Option<Consumable>, card: Option<&Card>) {
    w.id(joker.map(|j| j.id.obs_index()));
    w.id(cons.map(|c| c.to_global_index()));
    w.card(card);
}

/// 直接從狀態寫出緊湊觀測（PyO3 熱路徑用）
pub fn write_compact_observation(state: &EnvState, out: &mut [f32]) {
    debug_assert_eq!(out.len(), COMPACT_OBS_SIZE);
    let mut w = W::new(out);

    let mut sc = [0f32; SCALAR_COUNT];
    write_scalars(state, &mut sc);
    w.dense(&sc);

    let mut sel = [0f32; HAND_SIZE];
    for (i, v) in sel.iter_mut().enumerate() {
        *v = b(((state.selected_mask >> i) & 1) == 1);
    }
    w.dense(&sel);
    for i in 0..HAND_SIZE {
        w.card(state.hand.get(i));
    }

    // 目前選的牌的牌型（選到面朝下的牌時遊戲顯示 "????"：給 High Card，不洩漏）
    let selected = build_selected_hand(&state.hand, state.selected_mask);
    let hand_id = if selected.is_empty() || selected.iter().any(|c| c.face_down) {
        HandId::HighCard
    } else {
        score_hand(&selected).id
    };
    w.id(Some(obs_hand_type(hand_id)));

    let mut deck = [0f32; 52];
    for c in &state.deck {
        deck[card_index(*c)] += 0.25;
    }
    w.dense(&deck);

    for i in 0..JOKER_SLOTS {
        match state.jokers.get(i) {
            // Amber Acorn 翻面：看不到是哪張
            Some(j) if j.face_down => {
                w.id(None);
                w.dense(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
            Some(j) => {
                w.id(Some(j.id.obs_index()));
                let m = joker_marks(j);
                w.dense(&[0.0, b(!j.is_active()), m[4], m[5], m[6], m[3], m[0], m[1], m[2]]);
            }
            None => {
                w.id(None);
                w.dense(&[0.0; 9]);
            }
        }
    }

    for i in 0..SHOP_JOKER_COUNT {
        match state.shop.items.get(i) {
            Some(it) => {
                let (j, c, card) = match &it.other {
                    None => (Some(&it.joker), None, None),
                    Some(ShopCard::Consumable(c)) => (None, Some(*c), None),
                    Some(ShopCard::Playing(card)) => (None, None, Some(card)),
                };
                write_item(&mut w, j, c, card);
                let m = j.map(joker_marks).unwrap_or([0.0; 7]);
                w.dense(&[m[0], m[1], m[2], m[3], m[4], m[5], m[6], it.cost as f32 / 20.0]);
            }
            None => {
                write_item(&mut w, None, None, None);
                w.dense(&[0.0; 8]);
            }
        }
    }

    w.id(state.visible_boss().map(|b| b.to_int() as usize));
    w.id(Some(state.deck_type.to_index()));
    w.id(Some(state.stake.to_index()));

    let mut v = [0f32; VOUCHER_FEATURES];
    for o in &state.voucher_effects.owned {
        v[o.to_index()] = 1.0; // 32 張 Voucher 各一格（every_voucher_and_tag_has_an_observation_slot）
    }
    w.dense(&v);
    for i in 0..SHOP_VOUCHER_COUNT {
        let s = state.shop_vouchers.get(i);
        w.id(s.map(|v| v.to_index()));
        w.dense(&[s.map(|v| state.voucher_effects.apply_discount(v.cost()) as f32 / 20.0).unwrap_or(0.0)]);
    }

    for i in 0..CONSUMABLE_SLOT_COUNT {
        let c = state.consumables.items().get(i);
        w.id(c.map(|c| c.to_global_index()));
        w.dense(&[
            b(c.is_some() && state.consumables.is_negative(i)),
            if c.is_some() { state.consumable_sell_value(i) as f32 / 10.0 } else { 0.0 },
        ]);
    }

    let mut tags = [0f32; TAG_FEATURES];
    for t in state.tags.iter().filter(|t| !t.used) {
        let i = t.id.to_index();
        tags[i] = (tags[i] + 0.2).min(1.0);
    }
    w.dense(&tags);
    // 選 Blind 時看得到 Small / Big Blind 跳過會給的 Tag（已打過或已跳過的不顯示）
    let next = state.next_blind();
    for k in 0..2 {
        let still = match k {
            0 => next == crate::game::BlindType::Small,
            _ => next != crate::game::BlindType::Boss,
        };
        w.id(state.blind_tags[k].filter(|_| still).map(|t| t.to_index()));
    }

    for i in 0..SHOP_PACK_COUNT {
        let p = state.shop_packs.get(i);
        w.id(p.map(|p| p.pack_type.to_index()));
        w.id(p.map(|p| p.pack_size.to_index()));
        w.dense(&[p.map(|p| p.cost as f32 / 10.0).unwrap_or(0.0)]);
    }

    let pack = state.open_pack.as_ref();
    w.id(pack.map(|p| p.pack_type.to_index()));
    w.id(pack.map(|p| p.pack_size.to_index()));
    w.dense(&[pack.map(|p| p.choose_left as f32 / 2.0).unwrap_or(0.0)]);
    for i in 0..PACK_SLOTS {
        match pack.and_then(|p| p.cards.get(i)) {
            Some(PackCard::Joker(j)) => {
                write_item(&mut w, Some(j), None, None);
                w.dense(&joker_marks(j));
            }
            Some(PackCard::Consumable(c)) => {
                write_item(&mut w, None, Some(*c), None);
                w.dense(&[0.0; 7]);
            }
            Some(PackCard::Playing(card)) => {
                write_item(&mut w, None, None, Some(card));
                w.dense(&[0.0; 7]);
            }
            None => {
                write_item(&mut w, None, None, None);
                w.dense(&[0.0; 7]);
            }
        }
    }

    #[cfg(debug_assertions)]
    assert_eq!(w.f, SCHEMA.len());
    debug_assert_eq!(w.o, COMPACT_RAW);
    let o = w.o;
    out[o..].fill(0.0);
}

/// 緊湊觀測 → 完整觀測（Id 展開成 one-hot）
pub fn decompress_observation(c: &[f32]) -> Vec<f32> {
    let mut full = Vec::with_capacity(FULL_SIZE);
    let mut o = 0usize;
    for fld in SCHEMA {
        match fld.kind {
            Kind::Dense => {
                full.extend_from_slice(&c[o..o + fld.width]);
                o += fld.width;
            }
            Kind::Id => {
                let hot = (c[o] as usize).checked_sub(1); // 0 = 沒有
                for k in 0..fld.width {
                    full.push(if hot == Some(k) { 1.0 } else { 0.0 });
                }
                o += 1;
            }
        }
    }
    full
}

/// 完整觀測 → 緊湊觀測
pub fn compress_observation(full: &[f32], out: &mut [f32]) {
    let mut i = 0usize;
    let mut o = 0usize;
    for fld in SCHEMA {
        match fld.kind {
            Kind::Dense => {
                out[o..o + fld.width].copy_from_slice(&full[i..i + fld.width]);
                o += fld.width;
            }
            Kind::Id => {
                out[o] = match full[i..i + fld.width].iter().position(|&v| v > 0.5) {
                    Some(k) => (k + 1) as f32,
                    None => 0.0,
                };
                o += 1;
            }
        }
        i += fld.width;
    }
    out[o..].fill(0.0);
}

/// 從遊戲狀態構建完整 observation tensor
pub fn observation_from_state(state: &EnvState) -> Tensor {
    let mut c = vec![0f32; COMPACT_OBS_SIZE];
    write_compact_observation(state, &mut c);
    let data = decompress_observation(&c);
    debug_assert_eq!(data.len(), OBS_SIZE as usize);
    Tensor { data, shape: vec![OBS_SIZE] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{JokerId, JokerSlot};

    #[test]
    fn observation_sizes_follow_the_schema() {
        let s = EnvState::new(42);
        let obs = observation_from_state(&s);
        assert_eq!(obs.data.len(), OBS_SIZE as usize);
        assert_eq!(FULL_SIZE, OBS_SIZE as usize);
        assert!(obs.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn compact_and_full_round_trip() {
        let mut s = EnvState::new(7);
        s.jokers.push(JokerSlot::new(JokerId::Blueprint));
        s.refresh_shop();
        let full = observation_from_state(&s).data;
        let mut c = vec![0f32; COMPACT_OBS_SIZE];
        compress_observation(&full, &mut c);
        let mut d = vec![0f32; COMPACT_OBS_SIZE];
        write_compact_observation(&s, &mut d);
        assert_eq!(c, d);
        assert_eq!(decompress_observation(&c), full);
    }

    #[test]
    fn joker_obs_index_covers_the_150_game_jokers() {
        let all = JokerId::all_available();
        assert_eq!(all.len(), 150);
        let mut seen = vec![false; 150];
        for j in all {
            seen[j.obs_index()] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }
}
