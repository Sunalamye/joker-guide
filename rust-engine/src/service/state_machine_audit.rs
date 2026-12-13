//! 狀態機與隱藏狀態機的稽核（0.3）：
//! - 階段轉移表：(階段, 卡包是否打開) × 動作類型 → 允許的下一個階段。表外的轉移、或表內從沒出現過的轉移都會失敗，
//!   所以任何一條狀態機的改變都要同時改這張表（見 docs/STATE_MACHINE_AUDIT.md）。
//! - 隱藏狀態的生命週期：每步、每個 Blind、每家商店、每個 Ante、每個卡包要歸零 / 重擲的欄位。

use std::collections::{BTreeMap, BTreeSet};

use rand::prelude::*;
use rand::rngs::StdRng;

use crate::game::{Stage, ACTION_TYPE_COUNT, MAX_STEPS};
use crate::service::invariant_tests::{fuzz_start, legal_actions};
use crate::service::{execute_step_logic, EnvState};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    PreBlind,
    PreBlindPack,
    Blind,
    PostBlind,
    Shop,
    ShopPack,
    End,
}

pub fn phase(s: &EnvState) -> Phase {
    match (s.stage, s.open_pack.is_some()) {
        (Stage::PreBlind, false) => Phase::PreBlind,
        (Stage::PreBlind, true) => Phase::PreBlindPack,
        (Stage::Blind, _) => Phase::Blind,
        (Stage::PostBlind, _) => Phase::PostBlind,
        (Stage::Shop, false) => Phase::Shop,
        (Stage::Shop, true) => Phase::ShopPack,
        (Stage::End(_), _) => Phase::End,
    }
}

pub type Edges = BTreeMap<(Phase, i32), BTreeSet<Phase>>;

/// 隨機合法動作跑 `games` 局，記下觀察到的轉移（步數上限造成的結束不算）
pub fn observe_edges(games: u64, mut on_step: impl FnMut(&EnvState, i32, u32, &EnvState)) -> Edges {
    let mut edges = Edges::new();
    for seed in 1..=games {
        let mut rng = StdRng::seed_from_u64(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let mut s = fuzz_start(seed, &mut rng, seed % 2 == 0);
        let explore = [0.3, 0.7, 1.0][(seed % 3) as usize];
        for _ in 0..MAX_STEPS as usize + 10 {
            if matches!(s.stage, Stage::End(_)) {
                break;
            }
            let legal = legal_actions(&s, rng.gen());
            if legal.is_empty() {
                break;
            }
            // 偏向推進遊戲的動作，否則隨機局很少走到商店後段
            let (t, aid) = if rng.gen_bool(explore) {
                legal[rng.gen_range(0..legal.len())]
            } else {
                let prefer = [1, 0, 3, 4, 13, 5, 12, 6];
                prefer
                    .iter()
                    .find_map(|&p| legal.iter().find(|a| a.0 == p).copied())
                    .unwrap_or(legal[0])
            };
            let before = s.clone();
            execute_step_logic(&mut s, t, aid, &[]);
            if s.episode_step >= MAX_STEPS {
                break;
            }
            on_step(&before, t, aid, &s);
            edges.entry((phase(&before), t)).or_default().insert(phase(&s));
        }
    }
    edges
}

pub fn action_name(t: i32) -> &'static str {
    [
        "SELECT", "PLAY", "DISCARD", "SELECT_BLIND", "CASH_OUT", "BUY_JOKER", "NEXT_ROUND", "REROLL",
        "SELL_JOKER", "SKIP_BLIND", "USE_CONSUMABLE", "BUY_VOUCHER", "BUY_PACK", "PICK_PACK_CARD",
        "SKIP_PACK", "REROLL_BOSS", "SELL_CONSUMABLE", "PLAY_BEST", "DISCARD_BEST",
    ][t as usize]
}

/// 0.3 的階段轉移表：(階段, 動作) → 允許的下一個階段。
/// `required`：隨機對局裡一定要看得到（沒看到代表那條路斷了）；`rare`：允許但很少發生。
pub fn expected_edges() -> (Edges, Edges) {
    use crate::game::*;
    use Phase::*;
    let mut required = Edges::new();
    let mut rare = Edges::new();
    let add = |m: &mut Edges, p: Phase, t: i32, to: &[Phase]| {
        m.entry((p, t)).or_default().extend(to.iter().copied());
    };
    // 選 Blind 的畫面：選 / 跳過（Tag 的卡包當場打開）、賣、用、重抽 Boss
    add(&mut required, PreBlind, ACTION_TYPE_SELECT_BLIND, &[Blind]);
    add(&mut rare, PreBlind, ACTION_TYPE_SELECT_BLIND, &[End]); // 進 Blind 就沒牌可出（HSM-11）
    add(&mut required, PreBlind, ACTION_TYPE_SKIP_BLIND, &[PreBlind, PreBlindPack]);
    for t in [ACTION_TYPE_SELL_JOKER, ACTION_TYPE_USE_CONSUMABLE, ACTION_TYPE_SELL_CONSUMABLE, ACTION_TYPE_REROLL_BOSS] {
        add(&mut required, PreBlind, t, &[PreBlind]);
    }
    // Blind：出牌結束 Blind 或整局；Luchador / Verdant Leaf 賣掉後停用 Boss 可能直接過關
    add(&mut required, Blind, ACTION_TYPE_PLAY, &[Blind, PostBlind, End]);
    // 0.6 巨集：和 PLAY 一樣的轉移
    add(&mut required, Blind, crate::game::ACTION_TYPE_PLAY_BEST, &[Blind, PostBlind, End]);
    for t in [
        ACTION_TYPE_SELECT,
        ACTION_TYPE_DISCARD,
        crate::game::ACTION_TYPE_DISCARD_BEST,
        ACTION_TYPE_SELL_JOKER,
        ACTION_TYPE_USE_CONSUMABLE,
        ACTION_TYPE_SELL_CONSUMABLE,
    ] {
        add(&mut required, Blind, t, &[Blind]);
        add(&mut rare, Blind, t, &[End]); // 沒牌可出（HSM-11）
    }
    add(&mut rare, Blind, ACTION_TYPE_SELL_JOKER, &[PostBlind]);
    // 結算畫面
    add(&mut required, PostBlind, ACTION_TYPE_CASH_OUT, &[Shop]);
    for t in [ACTION_TYPE_SELL_JOKER, ACTION_TYPE_USE_CONSUMABLE, ACTION_TYPE_SELL_CONSUMABLE] {
        add(&mut required, PostBlind, t, &[PostBlind]);
    }
    // 商店
    for t in [ACTION_TYPE_BUY_JOKER, ACTION_TYPE_REROLL, ACTION_TYPE_SELL_JOKER, ACTION_TYPE_USE_CONSUMABLE, ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_SELL_CONSUMABLE] {
        add(&mut required, Shop, t, &[Shop]);
    }
    add(&mut required, Shop, ACTION_TYPE_BUY_PACK, &[ShopPack]);
    add(&mut required, Shop, ACTION_TYPE_NEXT_ROUND, &[PreBlind]);
    add(&mut rare, Shop, ACTION_TYPE_NEXT_ROUND, &[End]); // 打過 Ante 8 的 Boss
    // 卡包（商店買的 / Tag 給的）：選牌、拿、跳過，也能賣、用
    for (p, back) in [(ShopPack, Shop), (PreBlindPack, PreBlind)] {
        for t in [ACTION_TYPE_SELECT, ACTION_TYPE_SELL_JOKER, ACTION_TYPE_USE_CONSUMABLE, ACTION_TYPE_SELL_CONSUMABLE] {
            add(&mut required, p, t, &[p]);
        }
        add(&mut required, p, ACTION_TYPE_PICK_PACK_CARD, &[p, back]);
        add(&mut required, p, ACTION_TYPE_SKIP_PACK, &[back]);
    }
    // 下一個 Tag 卡包接著開（兩個卡包 Tag 才會發生；k_pack_tags_open_mega_packs_right_away 有直接測）
    add(&mut rare, PreBlindPack, ACTION_TYPE_SKIP_PACK, &[PreBlindPack]);
    (required, rare)
}

/// 隱藏狀態的生命週期：每一步之後檢查，回傳違反的規則
pub fn lifecycle_violations(before: &EnvState, t: i32, after: &EnvState) -> Vec<String> {
    use crate::game::*;
    let mut v = Vec::new();
    let mut fail = |cond: bool, msg: &str| {
        if !cond {
            v.push(format!("{msg} (action {} {:?} -> {:?})", action_name(t), phase(before), phase(after)));
        }
    };
    if matches!(after.stage, Stage::End(_)) {
        return v;
    }
    let (pb, pa) = (phase(before), phase(after));
    // 每步的閂鎖：只有對應的動作會設定
    fail(
        after.last_bought == crate::game::shop::BoughtKind::Nothing || t == ACTION_TYPE_BUY_JOKER || t == ACTION_TYPE_BUY_PACK,
        "bought latch",
    );
    fail(after.last_sold_joker_id == -1 || t == ACTION_TYPE_SELL_JOKER, "sold latch");
    // 0.6：買到 Joker 的閂鎖只在買到 Joker 的那一步有值，而且就是新加進來的那張
    fail(
        (after.last_bought_joker_id == -1) == (after.last_bought != crate::game::shop::BoughtKind::Joker),
        "bought joker latch",
    );
    fail(after.last_tag_id == -1 || t == ACTION_TYPE_SKIP_BLIND, "tag latch");
    fail(
        after.last_consumable_id == -1
            || matches!(t, ACTION_TYPE_USE_CONSUMABLE | ACTION_TYPE_PICK_PACK_CARD | ACTION_TYPE_SELECT_BLIND),
        "consumable latch",
    );
    // 消耗品容量每步都是由牌組與 Voucher 算出的值（不會留著舊值）
    let mut synced = after.clone();
    synced.sync_consumable_capacity();
    fail(synced.consumables.capacity == after.consumables.capacity, "consumable capacity stale");
    // 不在 Blind、也沒開 Arcana / Spectral 卡包時，手上沒有牌、沒有選牌
    if pa != Phase::Blind && after.open_pack.is_none() {
        fail(after.hand.is_empty(), "hand outside a blind");
        fail(after.selected_mask == 0, "selection outside a blind");
    }
    // 卡包：開著就還有牌可拿、還能拿；關掉時翻面 / 強制 / debuff 標記都清掉
    if let Some(p) = &after.open_pack {
        fail(p.choose_left >= 1 && !p.cards.is_empty(), "open pack has picks");
        fail(after.stage == Stage::Shop || after.stage == Stage::PreBlind, "pack outside shop / blind select");
    }
    if before.open_pack.is_some() && after.open_pack.is_none() {
        fail(after.deck.iter().all(|c| !c.face_down && !c.forced), "pack hand flags cleared");
    }
    // 進 Blind：本 Blind 的計數歸零
    if pb != Phase::Blind && pa == Phase::Blind {
        fail(after.discards_used_this_blind == 0 && after.hands_played_this_blind == 0, "blind counters reset");
        fail(after.score == 0.0, "score reset");
        // 0.5 起觀測看得到（boss_block）：The Eye / The Mouth 用的牌型紀錄每個 Blind 從空的開始
        fail(after.played_hand_types.is_empty() && after.first_hand_type.is_none(), "blind hand-type record reset");
        // 0.6 power：這個 Blind 的最佳單手歸零；上一個有出牌的 Blind 的值接到 prev（沒出牌就保留更早的）
        fail(after.best_hand_score_blind == 0.0, "best hand score reset");
        let carried = if before.best_hand_score_blind > 0.0 { before.best_hand_score_blind } else { before.best_hand_score_prev };
        fail(after.best_hand_score_prev == carried, "best hand score carried to prev");
    }
    // 0.6：出牌（PLAY 或巨集 PLAY_BEST）後，這個 Blind 的最佳單手 = max(之前, 這一手的分數)；其他動作不動它與 prev
    if pb == Phase::Blind && (t == ACTION_TYPE_PLAY || t == ACTION_TYPE_PLAY_BEST) {
        let gained = after.score - before.score;
        let want = if gained.is_finite() && gained > before.best_hand_score_blind { gained } else { before.best_hand_score_blind };
        fail(after.best_hand_score_blind == want, "best hand score is the best single play");
        fail(after.best_hand_score_prev == before.best_hand_score_prev, "prev untouched by a play");
    } else if !(pb != Phase::Blind && pa == Phase::Blind) {
        fail(
            after.best_hand_score_blind == before.best_hand_score_blind && after.best_hand_score_prev == before.best_hand_score_prev,
            "best hand score only changes on a play or a blind entry",
        );
    }
    // Blind 裡：牌型紀錄與這個 Blind 打出的手數一致（每手都記，包括被 Boss 擋掉的）
    if pa == Phase::Blind {
        fail(after.played_hand_types.len() == after.hands_played_this_blind as usize, "hand-type record length");
        // 被 Boss 擋掉的第一手（例如 The Psychic 少於 5 張）不設定；The Mouth 下第一手不會被擋，所以一定有
        if after.active_boss() == Some(BossBlind::TheMouth) {
            fail(after.first_hand_type.is_some() == (after.hands_played_this_blind > 0), "mouth hand set after a play");
        }
        fail(after.hands_played_this_blind > 0 || after.first_hand_type.is_none(), "first hand type before any play");
    }
    // 進商店：Reroll 次數歸零、格數正確、獎金已發
    if pb == Phase::PostBlind && pa == Phase::Shop {
        fail(after.shop.reroll_count == 0, "reroll count reset");
        fail(after.shop.items.len() == after.shop_slot_count(), "shop slot count");
        fail(after.reward == 0 && after.juggle_hand_size == 0, "round state reset");
    }
    // 選 Blind 的畫面：這個 Ante 的 Tag 與 Boss 都已擲好（觀測看得到）
    if pa == Phase::PreBlind || pa == Phase::PreBlindPack {
        fail(after.blind_tags.iter().all(|t| t.is_some()), "offered tags rolled");
        fail(after.upcoming_boss.is_some(), "upcoming boss rolled");
    }
    // 新 Ante：重抽 Boss 的次數歸零
    if after.ante_num() != before.ante_num() && t == ACTION_TYPE_NEXT_ROUND {
        fail(!after.boss_rerolled_this_ante, "boss reroll flag reset");
    }
    v
}

/// 遮罩自身一致：有參數的動作類型，類型那一格 = 參數段裡有沒有任何一格；選牌段只標得到真的手牌
pub fn mask_consistency_violations(s: &EnvState) -> Vec<String> {
    use crate::game::*;
    use crate::service::action_mask::mask_offsets;
    let m = crate::service::action_mask_from_state(s, false).data;
    let o = mask_offsets();
    let on = |i: usize| m[i] > 0.5;
    let any = |a: usize, n: usize| (a..a + n).any(on);
    let mut v = Vec::new();
    let segs = [
        (ACTION_TYPE_SELECT_BLIND, o.blind, 3),
        (ACTION_TYPE_BUY_JOKER, o.buy, SHOP_JOKER_COUNT),
        (ACTION_TYPE_SELL_JOKER, o.sell, JOKER_SLOTS),
        (ACTION_TYPE_USE_CONSUMABLE, o.use_c, CONSUMABLE_SLOT_COUNT),
        (ACTION_TYPE_BUY_VOUCHER, o.voucher, SHOP_VOUCHER_COUNT),
        (ACTION_TYPE_BUY_PACK, o.pack, SHOP_PACK_COUNT),
        (ACTION_TYPE_PICK_PACK_CARD, o.pick, PACK_SLOTS),
        (ACTION_TYPE_SELL_CONSUMABLE, o.sell_c, CONSUMABLE_SLOT_COUNT),
    ];
    // 1 格的 Reroll / Skip 頭與類型同一個條件
    let one = [(ACTION_TYPE_REROLL, o.reroll), (ACTION_TYPE_SKIP_BLIND, o.skip)];
    for (t, a) in one {
        if on(t as usize) != on(a) {
            v.push(format!("mask type {} vs its head", action_name(t)));
        }
    }
    for (t, a, n) in segs {
        if on(t as usize) != any(a, n) {
            v.push(format!("mask type {} vs its slots", action_name(t)));
        }
    }
    for i in 0..HAND_SIZE {
        let yes = on(o.select + 2 * i + 1);
        let want = on(ACTION_TYPE_SELECT as usize) && i < s.hand.len();
        if yes != want {
            v.push(format!("select bit {i} (hand {}, SELECT {})", s.hand.len(), on(0)));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 印出觀察到的轉移表：`cargo test --release --lib print_phase_edges -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_phase_edges() {
        let games = std::env::var("SM_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
        let edges = observe_edges(games, |_, _, _, _| {});
        for ((p, t), to) in &edges {
            println!("{p:?} {} -> {:?}", action_name(*t), to);
        }
        assert!(ACTION_TYPE_COUNT == 17);
    }

    /// 階段轉移表與隱藏狀態生命週期（任何狀態機的改變都要同時改 expected_edges / lifecycle_violations）
    #[test]
    fn phase_machine_and_hidden_state_lifecycles() {
        let mut bad: BTreeMap<String, usize> = BTreeMap::new();
        let edges = observe_edges(1500, |b, t, _aid, a| {
            for m in lifecycle_violations(b, t, a).into_iter().chain(mask_consistency_violations(a)) {
                *bad.entry(m).or_default() += 1;
            }
        });
        assert!(bad.is_empty(), "hidden-state lifecycle violations: {bad:#?}");
        let (required, rare) = expected_edges();
        let mut unexpected = Vec::new();
        for ((p, t), to) in &edges {
            for q in to {
                let ok = required.get(&(*p, *t)).is_some_and(|s| s.contains(q))
                    || rare.get(&(*p, *t)).is_some_and(|s| s.contains(q));
                if !ok {
                    unexpected.push(format!("{p:?} {} -> {q:?}", action_name(*t)));
                }
            }
        }
        assert!(unexpected.is_empty(), "transitions not in the table: {unexpected:#?}");
        let mut missing = Vec::new();
        for ((p, t), to) in &required {
            for q in to {
                if !edges.get(&(*p, *t)).is_some_and(|s| s.contains(q)) {
                    missing.push(format!("{p:?} {} -> {q:?}", action_name(*t)));
                }
            }
        }
        assert!(missing.is_empty(), "required transitions never seen: {missing:#?}");
    }
}
