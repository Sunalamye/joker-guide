//! 不變式搜尋（invariant hunting）與狀態機性質測試
//!
//! 每一步之後檢查下列不變式；`invariant_hunt_report` (ignored) 跑大量隨機對局並統計反例，
//! `prop_*` 系列為 proptest 版本（可 shrink 到最小反例）。
//!
//! I1  手牌 ≤ HAND_SIZE
//! I2  selected_mask ⊆ 手牌範圍，且 ≤ MAX_SELECTED 張
//! I3  Joker ≤ JOKER_SLOTS；消耗品 ≤ 容量 ≤ CONSUMABLE_SLOT_COUNT
//! I4  mask 合法的 (type,param) ⇒ 執行後狀態必有變化（合法動作不是 no-op）
//! I5  mask 不合法的 type ⇒ 執行後狀態不變（引擎與 mask 一致）
//! I6  未結束 ⇒ 至少一個合法 action_type（無死鎖）
//! I7  花錢的動作之後 money ≥ -debt_limit（Credit Card 賣掉後、Rental 租金、The Tooth 造成的負數是遊戲允許的）
//! I8  Blind ⇒ blind_type 有值、plays_left > 0、score < required
//! I9  PreBlind / Shop（沒有打開卡包時）⇒ 手牌、棄牌堆皆空，selected_mask = 0
//! I10 不涉及卡牌的動作（SELECT / CASH_OUT / NEXT_ROUND / REROLL / SKIP / BUY_JOKER / SELL / VOUCHER）不改變總牌數
//! I11 observation 長度 = OBS_SIZE 且全為有限值；mask 長度 = ACTION_MASK_SIZE
//! I12 ante ∈ [1, 8] 且單調不減
//! I13 隨機合法策略下對局必在 MAX_STEPS 前結束（活性）
//! I14 非 Boss 的 Blind 中不得有啟用中的 Boss
//! I15 plays_left、discards_left、待領 reward ≥ 0
//! I16 stage 為 End ⇔ done
//! I21 Boss 的翻面、強制選取、Crimson debuff 不會留到 Boss Blind 之外
//! I22 Cerulean Bell 生效時手上至多一張強制選取的牌，且有選牌時一定被選
//! I20 整手最佳牌型快取 == 直接計算（純效能快取不得改變任何行為）
//! I19 所有卡牌（牌庫、手牌、棄牌堆）rank ∈ 1..=13、suit ∈ 0..=3（觀測 card_index 的前提，見 Kani K5）
//! I18 決定性：同 seed + 同動作序列 ⇒ 每一步狀態指紋完全相同（PyO3/gRPC 對拍與重現 bug 的前提）
//! I17 容量安全網（enforce_observable_capacity）從未真正截斷（沒有靜默刪除手牌 / Joker / 消耗品）

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::game::{
    BlindType, Consumable, JokerId, JokerSlot, PlanetId, SpectralId, Stage, TarotId,
    ACTION_MASK_SIZE, ACTION_TYPE_BUY_JOKER, ACTION_TYPE_BUY_PACK, ACTION_TYPE_BUY_VOUCHER,
    ACTION_TYPE_CASH_OUT, ACTION_TYPE_COUNT, ACTION_TYPE_DISCARD, ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PLAY, ACTION_TYPE_REROLL, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_JOKER, ACTION_TYPE_SKIP_BLIND, ACTION_TYPE_USE_CONSUMABLE,
    CONSUMABLE_SLOT_COUNT, HAND_SIZE, JOKER_SLOTS, MAX_SELECTED, MAX_STEPS, OBS_SIZE,
    SHOP_JOKER_COUNT, SHOP_PACK_COUNT,
};
use crate::service::{action_mask_from_state, execute_step_logic, observation_from_state, EnvState};

const OFF: crate::service::action_mask::MaskOffsets = crate::service::action_mask::mask_offsets();
const SHOP_START: usize = OFF.buy;
const SELL_START: usize = OFF.sell;
const CONS_START: usize = OFF.use_c;
const PACK_START: usize = OFF.pack;

/// 狀態指紋：涵蓋 agent 可觀測與影響未來的所有欄位（不含 episode_step 與 rng）
pub fn fingerprint(s: &EnvState) -> String {
    let mut f = String::new();
    let _ = write!(
        f,
        "{:?}|{:?}|{:?}|{:?}|{}|{}|{}|{}|{}|{}|{}|",
        s.stage, s.blind_type, s.boss_blind, s.upcoming_boss, s.ante.to_int(), s.round,
        s.plays_left, s.discards_left, s.score, s.money, s.reward
    );
    let _ = write!(f, "{:?}|{}|{}|{}|", s.hand, s.deck.len(), s.discarded.len(), s.selected_mask);
    let _ = write!(f, "{:?}|{:?}|", s.jokers, s.consumables.items());
    let _ = write!(f, "{:?}|{:?}|{:?}|{:?}|", s.shop.items, s.shop_vouchers, s.shop_packs, s.open_pack);
    let _ = write!(f, "{:?}|{:?}|", s.consumables, s.boss_rerolled_this_ante);
    let _ = write!(f, "{}|{:?}|{:?}|", s.tags.len(), s.voucher_effects.owned, s.hand_levels);
    let _ = write!(f, "{}|{}|", s.blinds_skipped, s.rerolls_this_run);
    // 消耗品使用計數也是狀態（Fortune Teller、Constellation 等會讀）；少了它，The Emperor 剛好又生成一張
    // The Emperor 時 I4 會把「已使用」誤判成「無效果」
    let _ = write!(f, "{}|{}", s.tarots_used_this_run, s.planets_used_this_run);
    f
}

fn total_cards(s: &EnvState) -> usize {
    s.deck.len() + s.hand.len() + s.discarded.len()
}

fn is_done(s: &EnvState) -> bool {
    matches!(s.stage, Stage::End(_))
}

/// 列出 mask 中所有合法的 (action_type, action_id)（SELECT 用代表性子集）
pub fn legal_actions(s: &EnvState, select_choice: u32) -> Vec<(i32, u32)> {
    let m = action_mask_from_state(s, false).data;
    let mut out = Vec::new();
    for t in 0..ACTION_TYPE_COUNT as usize {
        if m[t] < 0.5 {
            continue;
        }
        let t = t as i32;
        match t {
            ACTION_TYPE_SELECT => {
                let n = s.hand.len().min(HAND_SIZE) as u32;
                let full = (1u32 << n) - 1;
                let mut mask = select_choice & full;
                if mask == 0 {
                    mask = 1;
                }
                out.push((t, mask));
            }
            ACTION_TYPE_BUY_JOKER => {
                for i in 0..SHOP_JOKER_COUNT {
                    if m[SHOP_START + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            ACTION_TYPE_SELL_JOKER => {
                for i in 0..JOKER_SLOTS {
                    if m[SELL_START + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            ACTION_TYPE_USE_CONSUMABLE => {
                for i in 0..CONSUMABLE_SLOT_COUNT {
                    if m[CONS_START + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            ACTION_TYPE_BUY_PACK => {
                for i in 0..SHOP_PACK_COUNT {
                    if m[PACK_START + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            crate::game::ACTION_TYPE_BUY_VOUCHER => {
                for i in 0..crate::game::SHOP_VOUCHER_COUNT {
                    if m[OFF.voucher + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            crate::game::ACTION_TYPE_PICK_PACK_CARD => {
                for i in 0..crate::game::PACK_SLOTS {
                    if m[OFF.pick + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            crate::game::ACTION_TYPE_SELL_CONSUMABLE => {
                for i in 0..CONSUMABLE_SLOT_COUNT {
                    if m[OFF.sell_c + i] > 0.5 {
                        out.push((t, i as u32));
                    }
                }
            }
            _ => out.push((t, 0)),
        }
    }
    out
}

/// 讓對局推進的啟發式選牌：在 ≤5 張子集中挑規則牌型最高者
fn best_select_mask(s: &EnvState) -> u32 {
    let rules = crate::game::JokerRules::from_jokers(&s.jokers);
    let n = s.hand.len().min(HAND_SIZE);
    let mut best = (0usize, 0u32, 1u32);
    for mask in 1u32..(1u32 << n) {
        let c = mask.count_ones();
        if c as usize > MAX_SELECTED {
            continue;
        }
        let cards = crate::service::build_selected_hand(&s.hand, mask);
        let id = crate::game::score_hand_with_rules(&cards, &rules).id.to_index();
        if (id, c) > (best.0, best.1) {
            best = (id, c, mask);
        }
    }
    best.2
}

/// 實際計分最高的出牌組合（複製狀態模擬 SELECT + PLAY），回傳 (mask, 得分)
#[cfg(test)]
fn best_scoring_mask(s: &EnvState) -> (u32, i64) {
    let n = s.hand.len().min(HAND_SIZE);
    let mut best = (1u32, i64::MIN);
    for mask in 1u32..(1u32 << n) {
        if mask.count_ones() as usize > MAX_SELECTED {
            continue;
        }
        let mut c = s.clone();
        c.selected_mask = mask;
        let before = c.score;
        execute_step_logic(&mut c, ACTION_TYPE_PLAY, 0, &[]);
        let gain = (c.score - before) as i64;
        if gain > best.1 {
            best = (mask, gain);
        }
    }
    best
}

#[derive(Default)]
pub struct Report {
    pub violations: BTreeMap<&'static str, (usize, String)>,
    pub steps: usize,
    pub games: usize,
    pub max_ante: i32,
}

impl Report {
    fn hit(&mut self, inv: &'static str, example: impl FnOnce() -> String) {
        let e = self.violations.entry(inv).or_insert((0, String::new()));
        if e.0 == 0 {
            e.1 = example();
        }
        e.0 += 1;
    }
}

/// 對單一狀態檢查所有逐步不變式
fn check_state(s: &EnvState, done: bool, r: &mut Report, ctx: &str) {
    // I21 Boss 留下的狀態不越過 Blind：不在 Boss Blind 中時，沒有翻面 / Crimson debuff 的 Joker，也沒有翻面或強制選取的牌
    let in_boss = s.stage == Stage::Blind && s.blind_type == Some(crate::game::BlindType::Boss);
    if !in_boss
        && (s.jokers.iter().any(|j| j.face_down || j.boss_debuffed)
            || s.hand.iter().chain(s.deck.iter()).chain(s.discarded.iter()).any(|c| c.face_down || c.forced))
    {
        r.hit("I21 boss state leaks", || format!("{ctx} stage={:?} bt={:?}", s.stage, s.blind_type));
    }
    // I22 Cerulean Bell 生效時手上恰好一張強制選取的牌，且它一定在選取裡（有選牌時）
    if in_boss && s.active_boss() == Some(crate::game::BossBlind::Cerulean) && !s.hand.is_empty() {
        let forced: Vec<usize> = (0..s.hand.len()).filter(|&i| s.hand[i].forced).collect();
        // 被強制的牌被消耗品摧毀時，遊戲要到下次抽牌才再強制一張，所以可以是 0 張
        let ok = forced.len() <= 1
            && forced.first().map(|&f| s.selected_mask == 0 || s.selected_mask & (1 << f) != 0).unwrap_or(true);
        if !ok {
            r.hit("I22 cerulean forced card", || format!("{ctx} forced={forced:?} mask={:b}", s.selected_mask));
        }
    }
    if s.hand.len() > HAND_SIZE {
        r.hit("I1 hand<=8", || format!("{ctx} hand={}", s.hand.len()));
    }
    let valid = if s.hand.is_empty() { 0 } else { (1u32 << s.hand.len().min(31)) - 1 };
    if s.selected_mask & !valid != 0 || s.selected_mask.count_ones() as usize > MAX_SELECTED {
        r.hit("I2 selection", || format!("{ctx} mask={:b} hand={}", s.selected_mask, s.hand.len()));
    }
    if s.jokers.len() > JOKER_SLOTS {
        r.hit("I3 jokers<=cap", || format!("{ctx} jokers={}", s.jokers.len()));
    }
    // 0.3：Negative 消耗品不佔「容量」，但總數不超過觀測的格數
    if s.consumables.used() > s.consumables.capacity
        || s.consumables.items().len() > CONSUMABLE_SLOT_COUNT
        || s.consumables.capacity > CONSUMABLE_SLOT_COUNT
    {
        r.hit("I3 consumables<=cap", || {
            format!("{ctx} items={} cap={}", s.consumables.items().len(), s.consumables.capacity)
        });
    }
    let mask = action_mask_from_state(s, done).data;
    if !done && !mask[..ACTION_TYPE_COUNT as usize].iter().any(|&v| v > 0.5) {
        r.hit("I6 no deadlock", || format!("{ctx} stage={:?} hand={} deck={}", s.stage, s.hand.len(), s.deck.len()));
    }
    if s.stage == Stage::Blind {
        if s.blind_type.is_none() || s.plays_left <= 0 || s.score >= s.required_score() {
            r.hit("I8 blind consistency", || {
                format!("{ctx} bt={:?} plays={} score={} req={}", s.blind_type, s.plays_left, s.score, s.required_score())
            });
        }
        if s.blind_type != Some(BlindType::Boss) && s.boss_blind.is_some() {
            r.hit("I14 boss only in boss blind", || format!("{ctx} bt={:?} boss={:?}", s.blind_type, s.boss_blind));
        }
    }
    // （打開 Arcana / Spectral 卡包時會發一手牌給 Tarot 用，那時候例外）
    if matches!(s.stage, Stage::PreBlind | Stage::Shop)
        && s.open_pack.is_none()
        && (!s.hand.is_empty() || !s.discarded.is_empty() || s.selected_mask != 0)
    {
        r.hit("I9 no cards outside blind", || {
            format!("{ctx} stage={:?} hand={} discarded={}", s.stage, s.hand.len(), s.discarded.len())
        });
    }
    let obs = observation_from_state(s).data;
    if obs.len() != OBS_SIZE as usize || obs.iter().any(|v| !v.is_finite()) {
        let bad: Vec<usize> = obs.iter().enumerate().filter(|(_, v)| !v.is_finite()).map(|(i, _)| i).take(5).collect();
        r.hit("I11 obs finite", || format!("{ctx} len={} nonfinite_idx={:?}", obs.len(), bad));
    }
    if mask.len() != ACTION_MASK_SIZE as usize {
        r.hit("I11 mask size", || format!("{ctx} len={}", mask.len()));
    }
    let a = s.ante.to_int();
    if !(1..=8).contains(&a) {
        r.hit("I12 ante range", || format!("{ctx} ante={a}"));
    }
    if s.plays_left < 0 || s.discards_left < 0 || s.reward < 0 {
        r.hit("I15 non-negative counters", || {
            format!("{ctx} plays={} discards={} reward={}", s.plays_left, s.discards_left, s.reward)
        });
    }
    if let Some(c) = s.deck.iter().chain(s.hand.iter()).chain(s.discarded.iter())
        .find(|c| crate::game::rules::card_slot(c.rank, c.suit).is_none())
    {
        r.hit("I19 valid cards", || format!("{ctx} card={c:?}"));
    }
    {
        let rules = crate::game::JokerRules::from_jokers(&s.jokers);
        let cached = s.best_hand_type_cached(&rules);
        if cached != crate::game::scoring::best_hand_type(&s.hand, &rules) {
            r.hit("I20 best-hand cache coherent", || format!("{ctx} cached={cached:?} hand={:?}", s.hand));
        }
    }
    if s.capacity_clamps > 0 {
        r.hit("I17 no silent clamping", || format!("{ctx} clamps={}", s.capacity_clamps));
    }
    if done != is_done(s) {
        r.hit("I16 done<=>End", || format!("{ctx} done={done} stage={:?}", s.stage));
    }
}

/// 檢查單步的動作層不變式（I4、I5、I10、I12 單調）
fn check_transition(s: &EnvState, r: &mut Report, select_choice: u32, ctx: &str) {
    let fp = fingerprint(s);
    let legal = legal_actions(s, select_choice);
    let legal_types: Vec<i32> = legal.iter().map(|a| a.0).collect();
    for &(t, aid) in &legal {
        let mut c = s.clone();
        let before_cards = total_cards(&c);
        let res = execute_step_logic(&mut c, t, aid, &[]);
        // 卡包裡重選成同樣的牌是合法的空動作（遊戲裡點同一組牌也什麼都不變）
        let same_pack_selection = t == crate::game::ACTION_TYPE_SELECT
            && s.open_pack.is_some()
            && crate::game::rules::clamp_selection(aid, s.hand.len()) == s.selected_mask;
        if fingerprint(&c) == fp && !res.done && !same_pack_selection {
            r.hit("I4 legal=>effect", || format!("{ctx} type={t} id={aid} stage={:?}", s.stage));
        }
        let card_neutral = matches!(
            t,
            ACTION_TYPE_SELECT
                | ACTION_TYPE_CASH_OUT
                | ACTION_TYPE_NEXT_ROUND
                | ACTION_TYPE_REROLL
                | ACTION_TYPE_SKIP_BLIND
                | ACTION_TYPE_BUY_JOKER
                | ACTION_TYPE_SELL_JOKER
                | ACTION_TYPE_BUY_VOUCHER
        );
        // （0.3：Standard Tag 的卡包在跳過時只是打開，牌要用 PICK_PACK_CARD 拿，所以跳過本身不加牌）
        // 買商店裡的撲克牌（Magic Trick / Illusion）會加一張牌
        let allowed = if t == ACTION_TYPE_BUY_JOKER
            && matches!(s.shop.items.get(aid as usize).and_then(|i| i.other.as_ref()), Some(crate::game::shop::ShopCard::Playing(_)))
        {
            1
        } else {
            0
        };
        if card_neutral && total_cards(&c) != before_cards + allowed {
            r.hit("I10 card conservation", || {
                format!("{ctx} type={t} cards {before_cards}->{} jokers={:?}", total_cards(&c),
                    s.jokers.iter().map(|j| j.id).collect::<Vec<_>>())
            });
        }
        if c.ante.to_int() < s.ante.to_int() {
            r.hit("I12 ante monotone", || format!("{ctx} type={t}"));
        }
    }
    for t in 0..ACTION_TYPE_COUNT {
        if legal_types.contains(&t) {
            continue;
        }
        for aid in [0u32, 1] {
            let mut c = s.clone();
            execute_step_logic(&mut c, t, aid, &[]);
            if fingerprint(&c) != fp && !is_done(&c) {
                r.hit("I5 illegal=>no-op", || {
                    format!("{ctx} type={t} id={aid} stage={:?} money={} jokers={}", s.stage, s.money, s.jokers.len())
                });
            }
        }
    }
}

/// 隨機起始狀態：可選擇給予隨機 Joker / 消耗品 / 金錢以擴大覆蓋
pub(crate) fn fuzz_start(seed: u64, rng: &mut StdRng, enrich: bool) -> EnvState {
    // 1/3 的對局使用隨機牌組 / 難度（訓練預設只用 Standard + White，其餘路徑也要覆蓋）
    let mut s = if seed % 3 == 1 {
        let decks = crate::game::DeckType::all();
        let stakes = crate::game::Stake::all();
        EnvState::new_with_config(
            seed.max(1),
            decks[rng.gen_range(0..decks.len())],
            stakes[rng.gen_range(0..stakes.len())],
        )
    } else {
        EnvState::new(seed.max(1))
    };
    if enrich {
        let pool = JokerId::all_shop_eligible();
        let n = rng.gen_range(0..=JOKER_SLOTS);
        for _ in 0..n {
            let mut j = JokerSlot::new(pool[rng.gen_range(0..pool.len())]);
            j.is_negative = rng.gen_bool(0.1);
            j.is_eternal = rng.gen_bool(0.1);
            s.jokers.push(j);
        }
        s.jokers.truncate(s.effective_joker_slot_limit());
        for _ in 0..rng.gen_range(0..=2) {
            let c = match rng.gen_range(0..3) {
                0 => Consumable::Tarot(TarotId::all()[rng.gen_range(0..TarotId::all().len())]),
                1 => Consumable::Planet(PlanetId::all()[rng.gen_range(0..PlanetId::all().len())]),
                _ => Consumable::Spectral(SpectralId::all()[rng.gen_range(0..SpectralId::all().len())]),
            };
            s.consumables.add(c);
        }
        s.money = rng.gen_range(0..60);
        // 1/4 的對局直接從任一 Boss（含 Showdown）開打，讓 28 個 Boss 都被走到
        if seed % 4 == 0 {
            let all: Vec<crate::game::BossBlind> = crate::game::BossBlind::regular_bosses()
                .iter()
                .chain(crate::game::BossBlind::showdown_bosses())
                .copied()
                .collect();
            s.blind_type = Some(crate::game::BlindType::Big);
            s.upcoming_boss = Some(all[rng.gen_range(0..all.len())]);
        }
    }
    s
}

/// 跑一局：policy 混合「推進型啟發式」與「均勻隨機合法動作」
pub fn run_game(seed: u64, explore: f64, enrich: bool, deep_checks: bool, r: &mut Report) {
    run_game_until(seed, explore, enrich, deep_checks, r, usize::MAX);
}

/// 同 run_game，但在第 `stop_at` 步之前停下並回傳當下狀態（用於重現反例）
pub fn run_game_until(
    seed: u64,
    explore: f64,
    enrich: bool,
    deep_checks: bool,
    r: &mut Report,
    stop_at: usize,
) -> EnvState {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut s = fuzz_start(seed, &mut rng, enrich);
    let mut done = false;
    let mut steps = 0usize;
    while !done {
        if steps == stop_at {
            return s;
        }
        let ctx = format!("seed={seed} step={steps} ante={}", s.ante.to_int());
        let select_choice: u32 = rng.gen();
        check_state(&s, false, r, &ctx);
        if deep_checks {
            check_transition(&s, r, select_choice, &ctx);
        }
        let legal = legal_actions(&s, select_choice);
        if legal.is_empty() {
            break;
        }
        let (t, aid) = if rng.gen_bool(explore) {
            legal[rng.gen_range(0..legal.len())]
        } else {
            let has = |x: i32| legal.iter().find(|a| a.0 == x).copied();
            has(ACTION_TYPE_PLAY)
                .or_else(|| has(ACTION_TYPE_SELECT).map(|_| (ACTION_TYPE_SELECT, best_select_mask(&s))))
                .or_else(|| has(ACTION_TYPE_SELECT_BLIND))
                .or_else(|| has(ACTION_TYPE_CASH_OUT))
                .or_else(|| has(ACTION_TYPE_BUY_JOKER))
                .or_else(|| has(ACTION_TYPE_NEXT_ROUND))
                .unwrap_or(legal[0])
        };
        let money_before = s.money;
        // The Tooth 每打出一張扣 $1，遊戲允許因此變負數
        let tooth = s.active_boss() == Some(crate::game::BossBlind::TheTooth);
        let res = execute_step_logic(&mut s, t, aid, &[]);
        // I7：花錢（錢減少）的動作不能讓錢低於負債上限。賣掉 Credit Card 時錢會增加但上限歸零，
        // 遊戲允許之後停在負數（只是不能再花錢），所以不算違反
        // Rental 的租金在回合結束一定扣（遊戲允許因此變負數），所以有 Rental Joker 時不檢查
        let has_rental = s.jokers.iter().any(|j| j.is_rental);
        if !has_rental && !tooth && s.money < money_before && s.money < -s.debt_limit() {
            r.hit("I7 money>=-debt", || format!("{ctx} type={t} money {money_before}->{} debt_limit={}", s.money, s.debt_limit()));
        }
        done = res.done;
        steps += 1;
        r.steps += 1;
        if t == ACTION_TYPE_DISCARD || t == ACTION_TYPE_USE_CONSUMABLE || t == ACTION_TYPE_BUY_PACK {
            // 這些動作可合法改變牌數，不納入 I10
        }
    }
    check_state(&s, true, r, &format!("seed={seed} final"));
    if !done || s.episode_step >= MAX_STEPS {
        r.hit("I13 liveness", || format!("seed={seed} ended_by_step_cap steps={steps}"));
    }
    r.games += 1;
    r.max_ante = r.max_ante.max(s.ante.to_int());
    s
}

pub fn format_report(r: &Report) -> String {
    let mut out = format!("games={} steps={} max_ante={}\n", r.games, r.steps, r.max_ante);
    if r.violations.is_empty() {
        out.push_str("no violations\n");
    }
    for (k, (n, ex)) in &r.violations {
        let _ = writeln!(out, "{k:32} count={n:6}  e.g. {ex}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// 參考基準：極簡貪婪策略（每次都打「牌型最高、張數最多」的組合，不棄牌；買得起就買第一個 Joker；
    /// 其餘階段走主線）。用來判斷 RL 策略在 Ante 1 的表現是否合理。
    /// `GREEDY_GAMES=2000 cargo test --release --lib greedy_baseline -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn greedy_baseline_report() {
        let games: u64 = std::env::var("GREEDY_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        // GREEDY_MODE=score：用引擎實際計分挑組合（含 Joker），不夠過關時棄掉組合外的牌
        let score_mode = std::env::var("GREEDY_MODE").map(|v| v == "score").unwrap_or(false);
        let mut pending_discard = false;
        let mut hist = BTreeMap::new();
        let mut deaths = BTreeMap::new();
        let mut wins = 0;
        for g in 0..games {
            let mut s = EnvState::new(g + 1);
            let mut done = false;
            let mut steps = 0;
            while !done && steps < 3000 {
                steps += 1;
                let legal = legal_actions(&s, 0);
                let has = |t: i32| legal.iter().find(|a| a.0 == t).copied();
                let act = if s.stage == crate::game::Stage::Blind {
                    if s.selected_mask == 0 {
                        if score_mode {
                            let (mask, gain) = best_scoring_mask(&s);
                            let need = (s.required_score() - s.score).max(0.0).min(i64::MAX as f64) as i64;
                            // 期望不夠過關且還有棄牌：保留最佳組合，棄掉其餘最多 5 張
                            if gain * (s.plays_left as i64) < need && s.discards_left > 0 && has(ACTION_TYPE_DISCARD).is_some() {
                                let n = s.hand.len().min(HAND_SIZE);
                                let mut rest: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 0).collect();
                                rest.sort_by_key(|&i| s.hand[i].rank);
                                let dm = rest.iter().take(MAX_SELECTED).fold(0u32, |m, &i| m | 1 << i);
                                pending_discard = dm != 0;
                                (ACTION_TYPE_SELECT, if dm != 0 { dm } else { mask })
                            } else {
                                pending_discard = false;
                                (ACTION_TYPE_SELECT, mask)
                            }
                        } else {
                            (ACTION_TYPE_SELECT, best_select_mask(&s))
                        }
                    } else if pending_discard && has(ACTION_TYPE_DISCARD).is_some() {
                        pending_discard = false;
                        has(ACTION_TYPE_DISCARD).unwrap()
                    } else {
                        has(ACTION_TYPE_PLAY).unwrap_or(legal[0])
                    }
                } else if let Some(a) = has(ACTION_TYPE_BUY_JOKER) {
                    a
                } else if let Some(a) = has(ACTION_TYPE_SELECT_BLIND).or(has(ACTION_TYPE_CASH_OUT)).or(has(ACTION_TYPE_NEXT_ROUND)) {
                    a
                } else {
                    legal[0]
                };
                let (ante, blind) = (s.ante.to_int(), s.blind_type.map(|b| b.to_int()).unwrap_or(-1));
                let r = execute_step_logic(&mut s, act.0, act.1, &[]);
                done = r.done;
                if done {
                    let won = matches!(s.stage, crate::game::Stage::End(crate::game::GameEnd::Win));
                    *hist.entry(s.ante.to_int()).or_insert(0) += 1;
                    if won {
                        wins += 1;
                    } else {
                        *deaths.entry((ante, blind)).or_insert(0) += 1;
                    }
                }
            }
        }
        let mean: f64 = hist.iter().map(|(a, c)| (*a as f64) * (*c as f64)).sum::<f64>() / games as f64;
        println!("mode={}", if score_mode { "score+discard" } else { "hand-type" });
        println!("greedy baseline: games={games} mean_ante={mean:.3} wins={wins} ante_hist={hist:?}");
        println!("deaths by (ante, blind 0=small 1=big 2=boss): {deaths:?}");
    }

    /// 大量隨機對局的反例統計（`cargo test --release -- --ignored invariant_hunt --nocapture`）
    #[test]
    #[ignore]
    fn invariant_hunt_report() {
        let games: u64 = std::env::var("HUNT_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
        let mut r = Report::default();
        for seed in 1..=games {
            let explore = [0.05, 0.3, 1.0][(seed % 3) as usize];
            run_game(seed, explore, seed % 2 == 0, true, &mut r);
        }
        println!("{}", format_report(&r));
    }

    #[test]
    #[ignore]
    fn debug_replay() {
        let seed: u64 = std::env::var("SEED").unwrap().parse().unwrap();
        let step: usize = std::env::var("STEP").unwrap().parse().unwrap();
        // EXPLORE / ENRICH 可覆寫（重現 proptest 反例時用它印出的值）
        let explore: f64 = std::env::var("EXPLORE").ok().and_then(|v| v.parse().ok())
            .unwrap_or([0.05, 0.3, 1.0][(seed % 3) as usize]);
        let enrich = std::env::var("ENRICH").map(|v| v == "true").unwrap_or(seed % 2 == 0);
        let mut r = Report::default();
        let s = run_game_until(seed, explore, enrich, false, &mut r, step);
        let n = run_game_until(seed, explore, enrich, false, &mut Report::default(), step + 1);
        println!("NEXT clamps={} stage={:?} hand={} jokers={:?} cons={:?} cap={}", n.capacity_clamps, n.stage, n.hand.len(), n.jokers.iter().map(|j| j.id).collect::<Vec<_>>(), n.consumables.items(), n.consumables.capacity);
        println!("THIS clamps={} cons={:?} cap={} tags={:?}", s.capacity_clamps, s.consumables.items(), s.consumables.capacity, s.tags.iter().map(|t| (t.id, t.used)).collect::<Vec<_>>());
        println!("stage={:?} bt={:?} boss={:?} deck={} hand={} disc={}", s.stage, s.blind_type, s.boss_blind, s.deck.len(), s.hand.len(), s.discarded.len());
        println!("jokers={:?}", s.jokers.iter().map(|j| (j.id, j.enabled)).collect::<Vec<_>>());
        println!("hand={:?}", s.hand);
        let mut c = s.clone();
        let t: i32 = std::env::var("TYPE").map(|v| v.parse().unwrap()).unwrap_or(4);
        let id: u32 = std::env::var("ID").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        println!("selected_mask={:b} money={} boss={:?} last_used={:?}", s.selected_mask, s.money, s.boss_blind, s.last_used_consumable);
        execute_step_logic(&mut c, t, id, &[]);
        println!("after: stage={:?} deck={} hand={} disc={} cons={:?} sel={:b} money={} changed={}", c.stage, c.deck.len(), c.hand.len(), c.discarded.len(), c.consumables.items(), c.selected_mask, c.money, fingerprint(&c) != fingerprint(&s));
    }

    /// 記錄一局的 (動作, 指紋) 軌跡
    fn trajectory(seed: u64, explore: f64, enrich: bool) -> Vec<String> {
        let mut out = Vec::new();
        for step in 0..400 {
            let s = run_game_until(seed, explore, enrich, false, &mut Report::default(), step);
            out.push(fingerprint(&s));
            if matches!(s.stage, Stage::End(_)) {
                break;
            }
        }
        out
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 48, .. ProptestConfig::default() })]

        /// I18：同 seed 重放兩次，軌跡逐步一致
        #[test]
        fn prop_deterministic_replay(seed in 1u64..u64::MAX, explore in 0.0f64..1.0, enrich: bool) {
            let a = trajectory(seed, explore, enrich);
            let b = trajectory(seed, explore, enrich);
            prop_assert_eq!(a, b);
        }

        /// 所有不變式（含逐動作 I4/I5/I10）在隨機對局中成立
        #[test]
        fn prop_all_invariants_hold(seed in 1u64..u64::MAX, explore in 0.0f64..1.0, enrich: bool) {
            let mut r = Report::default();
            run_game(seed, explore, enrich, true, &mut r);
            prop_assert!(r.violations.is_empty(), "{}", format_report(&r));
        }
    }
}
