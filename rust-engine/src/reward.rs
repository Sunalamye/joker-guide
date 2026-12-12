//! 獎勵計算 —— `python-env/src/joker_env/reward.py`（RewardCalculator.calculate_info）的逐行移植。
//!
//! Python 版本仍是規格（spec）：gRPC / SB3 路徑照舊在 Python 算獎勵；這份實作只給 PyO3 快速路徑使用，
//! 並以差分測試（Python vs Rust，同一輸入序列逐步比對）與 P1–P10 性質測試（兩邊都跑）保證一致。
//! 全部使用 f64 並保持與 Python 相同的運算順序，使結果逐位元相同。

pub const ACTION_SELECT: i64 = 0;
pub const ACTION_PLAY: i64 = 1;
pub const ACTION_DISCARD: i64 = 2;
pub const ACTION_CASH_OUT: i64 = 4;
pub const ACTION_BUY_JOKER: i64 = 5;
pub const ACTION_NEXT_ROUND: i64 = 6;
pub const ACTION_REROLL: i64 = 7;
pub const ACTION_SELL_JOKER: i64 = 8;
pub const ACTION_SKIP_BLIND: i64 = 9;
pub const ACTION_USE_CONSUMABLE: i64 = 10;
pub const ACTION_BUY_VOUCHER: i64 = 11;
pub const ACTION_BUY_PACK: i64 = 12;

const STAGE_BLIND: i64 = 1;
const STAGE_SHOP: i64 = 3;
const BLIND_SMALL: i64 = 0;
const BLIND_BIG: i64 = 1;
const BLIND_BOSS: i64 = 2;
const GAME_END_NONE: i64 = 0;
const GAME_END_WIN: i64 = 1;
const GAME_END_LOSE: i64 = 2;
const HAND_STRAIGHT_FLUSH: i64 = 8;

const BUILD_PAIRS: usize = 0;
const BUILD_STRAIGHT: usize = 1;
const BUILD_FLUSH: usize = 2;

/// 對應 Python StepInfo
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepInfo {
    pub episode_step: i64,
    pub chips: i64,
    pub blind_target: i64,
    pub ante: i64,
    pub stage: i64,
    pub blind_type: i64,
    pub plays_left: i64,
    pub discards_left: i64,
    pub money: i64,
    pub score_delta: i64,
    pub money_delta: i64,
    pub last_action_type: i64,
    pub last_action_cost: i64,
    pub joker_count: i64,
    pub joker_slot_limit: i64,
    pub game_end: i64,
    pub blind_cleared: bool,
    pub cards_played: i64,
    pub cards_discarded: i64,
    pub hand_type: i64,
    pub tag_id: i64,
    pub consumable_id: i64,
    pub joker_sold_id: i64,
    pub best_shop_joker_cost: i64,
    pub flush_potential: f64,
    pub straight_potential: f64,
    pub pairs_potential: f64,
    pub joker_chip_contrib: f64,
    pub joker_mult_contrib: f64,
    pub joker_xmult_contrib: f64,
    pub score_efficiency: f64,
    pub boss_blind_id: i64,
    pub shop_quality_score: f64,
    pub reroll_count_this_shop: i64,
    /// 0.3：買到的商店格（0 = 沒買到、1 = Joker、2 = 消耗品、3 = 撲克牌；-1 = 舊引擎沒有這個欄位）
    pub shop_item_bought: i64,
    /// 0.6：買到的 Joker（JokerId 編號；-1 = 沒買到 Joker 或舊引擎）
    pub joker_bought_id: i64,
}

// ============================================================================
// 獎勵設定（#23）：與 Python `reward.RewardConfig` 讀同一份 JSON（configs/reward/*.json）
// 預設值 == 原本寫死的常數；所有 scale 預設 1.0（乘 1.0 在 f64 下是精確的 ⇒ 預設設定與舊版逐位元相同）
// ============================================================================
pub const REWARD_SCALE_KEYS: [&str; 11] = [
    "blind_clear", "play", "discard", "shop", "skip_blind", "consumable", "cash_out", "ante_progress",
    "joker_shortage", "idle_penalty", "boss_tiebreak",
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewardConfig {
    /// 勝利終局獎勵（原 5.0；E4 實驗 = 2.0）
    pub win_reward: f64,
    /// 失敗終局：lose_base + lose_progress · ante/8（原 −2.0 + 1.5·ante/8）
    pub lose_base: f64,
    pub lose_progress: f64,
    /// 各獎勵頻道的倍率，順序同 REWARD_SCALE_KEYS
    pub scale: [f64; 11],
    /// 0.6 商店獎勵修正（預設關，關著時與舊版逐位元相同）：
    /// 買到 xMult Joker 價值 ×2（XMULT_JOKER_IDS_06）、Ante ≥ 3 滿槽賣 Joker 不扣分、錢 > $25 時 Reroll 不扣基礎與飽和懲罰
    pub shop_fix: bool,
    /// 0.6 位勢獎勵塑形（Ng et al. 1999）：每步加 γ·Φ(s′) − Φ(s)，Φ = potential ×（這局過掉或跳過的 Blind 數 +
    /// Blind 中的 分數 / 目標，最多 1）；終局 Φ = 0。0 = 關（預設，與舊版逐位元相同）
    pub potential: f64,
    /// 位勢塑形的 γ（照 PPO 的 gamma）
    pub potential_gamma: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            win_reward: 5.0,
            lose_base: -2.0,
            lose_progress: 1.5,
            scale: [1.0; 11],
            shop_fix: false,
            potential: 0.0,
            potential_gamma: 0.99,
        }
    }
}

impl RewardConfig {
    /// 解析 JSON：`{"win_reward":2.0, "scale":{"play":0.0, ...}}`；缺的欄位用預設值，未知欄位直接報錯（避免打錯字默默無效）
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("reward config: {e}"))?;
        let obj = v.as_object().ok_or("reward config: top level must be an object")?;
        let mut c = Self::default();
        for (k, val) in obj {
            let num = |val: &serde_json::Value| val.as_f64().ok_or(format!("reward config: '{k}' must be a number"));
            match k.as_str() {
                "win_reward" => c.win_reward = num(val)?,
                "lose_base" => c.lose_base = num(val)?,
                "lose_progress" => c.lose_progress = num(val)?,
                "potential" => c.potential = num(val)?,
                "potential_gamma" => c.potential_gamma = num(val)?,
                "name" | "description" => {}
                "shop_fix" => {
                    c.shop_fix = val
                        .as_bool()
                        .or_else(|| val.as_f64().map(|x| x != 0.0))
                        .ok_or("reward config: 'shop_fix' must be a bool")?
                }
                "scale" => {
                    let so = val.as_object().ok_or("reward config: 'scale' must be an object")?;
                    for (sk, sv) in so {
                        let i = REWARD_SCALE_KEYS
                            .iter()
                            .position(|x| x == sk)
                            .ok_or(format!("reward config: unknown scale '{sk}' (known: {REWARD_SCALE_KEYS:?})"))?;
                        c.scale[i] = sv.as_f64().ok_or(format!("reward config: scale '{sk}' must be a number"))?;
                    }
                }
                _ => return Err(format!("reward config: unknown key '{k}'")),
            }
        }
        Ok(c)
    }

    #[inline]
    fn s(&self, key: usize) -> f64 {
        self.scale[key]
    }
}

const S_BLIND_CLEAR: usize = 0;
const S_PLAY: usize = 1;
const S_DISCARD: usize = 2;
const S_SHOP: usize = 3;
const S_SKIP: usize = 4;
const S_CONSUMABLE: usize = 5;
const S_CASH_OUT: usize = 6;
const S_ANTE: usize = 7;
const S_SHORTAGE: usize = 8;
const S_IDLE: usize = 9;
const S_BOSS_TIE: usize = 10;

// ============================================================================
// 表格
// ============================================================================
// 依 BossBlind::to_int；21 = The Water（舊版是自創的 TheHead）、27 = The Tooth。與 reward.py 的 BOSS_DIFFICULTY 相同
const BOSS_DIFFICULTY: [f64; 28] = [
    0.8, 1.4, 0.9, 1.0, 1.3, 1.1, 1.1, 1.1, 1.1, 1.2, 1.2, 1.1, 1.2, 0.9, 0.85, 0.95, 1.0, 0.95, 1.1, 1.3,
    1.4, 1.1, 1.5, 1.3, 1.1, 1.2, 1.2, 0.9,
];
// 0.3：遊戲的 24 種 Tag（自創的 Celestial Tag 已移除），順序與 TagId::all() 相同
const TAG_VALUES: [f64; 24] = [
    0.25, 0.40, 0.52, 0.20, 0.25, 0.35, 0.18, 0.30, 0.15, 0.12, 0.20, 0.15, 0.18, 0.20, 0.22, 0.10, 0.15, 0.12,
    0.06, 0.20, 0.12, 0.10, 0.08, 0.18,
];
const HAND_TYPE_BONUSES: [f64; 13] = [-0.03, -0.01, 0.02, 0.08, 0.11, 0.13, 0.16, 0.24, 0.30, 0.34, 0.30, 0.34, 0.40];

fn avg_tag_value() -> f64 {
    // Python: sum(TAG_VALUES.values()) / len(TAG_VALUES)（依插入順序加總）
    let mut s = 0.0f64;
    for v in TAG_VALUES {
        s += v;
    }
    s / TAG_VALUES.len() as f64
}

/// hand_type 屬於哪些 build（_BUILD_HANDS）
fn in_build(build: usize, hand: i64) -> bool {
    match build {
        BUILD_PAIRS => matches!(hand, 1 | 2 | 3 | 6 | 7 | 10 | 11),
        BUILD_STRAIGHT => matches!(hand, 4 | 8 | 9),
        BUILD_FLUSH => matches!(hand, 5 | 8 | 9 | 11 | 12),
        _ => false,
    }
}

// ============================================================================
// 小工具（Python 語義）
// ============================================================================
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    // Python: max(min_val, min(max_val, value))
    lo.max(hi.min(v))
}

fn floordiv(a: i64, b: i64) -> i64 {
    a.div_euclid(b) - if a.rem_euclid(b) != 0 && b < 0 { 1 } else { 0 }
}

fn stage_weight_early(ante: i64) -> f64 {
    if ante <= 2 {
        1.3
    } else if ante <= 4 {
        1.1
    } else if ante <= 6 {
        1.0
    } else {
        0.8
    }
}

fn stage_weight_late(ante: i64) -> f64 {
    if ante <= 2 {
        0.9
    } else if ante <= 4 {
        1.0
    } else if ante <= 6 {
        1.1
    } else {
        1.2
    }
}

// ============================================================================
// 獎勵函數（與 reward.py 同名）
// ============================================================================
pub fn blind_progress_signal(score_before: i64, score_after: i64, blind_target: i64, plays_left: i64, total_plays: i64) -> f64 {
    if blind_target <= 0 || score_after <= score_before {
        return 0.0;
    }
    let before_ratio = score_before as f64 / blind_target as f64;
    let after_ratio = score_after as f64 / blind_target as f64;
    let progress = 0.0f64.max(after_ratio - before_ratio);
    let mut reward = progress * 0.03;
    if before_ratio < 0.8 && 0.8 <= after_ratio {
        reward += 0.01;
    }
    let total_plays = total_plays.max(1);
    let plays_used = 0.max(total_plays - 0.max(plays_left));
    let expected_ratio = plays_used as f64 / total_plays as f64;
    if after_ratio > expected_ratio + 0.2 {
        reward += 0.005;
    }
    reward.min(0.05)
}

pub fn hand_setup_reward(prev_hand: i64, new_hand: i64, had_discard: bool) -> f64 {
    if !had_discard || prev_hand < 0 || new_hand < 0 {
        return 0.0;
    }
    let ps = if (0..13).contains(&prev_hand) { prev_hand } else { -1 };
    let ns = if (0..13).contains(&new_hand) { new_hand } else { -1 };
    if ps < 0 || ns < 0 {
        return 0.0;
    }
    if ns < ps {
        return -0.01;
    }
    if ns == ps {
        return 0.0;
    }
    let diff = ns - ps;
    let reward = if diff <= 2 {
        0.02
    } else if diff <= 4 {
        0.04
    } else {
        0.06 + 0.02f64.min((diff - 5) as f64 * 0.01)
    };
    reward.min(0.08)
}

pub fn potential_change_reward(of: f64, os: f64, op: f64, nf: f64, ns: f64, np: f64) -> f64 {
    let old_p = 0.40 * of + 0.35 * os + 0.25 * op;
    let new_p = 0.40 * nf + 0.35 * ns + 0.25 * np;
    (new_p - old_p) * 0.1
}

fn hand_type_bonus(hand_type: i64, ante: i64) -> f64 {
    if hand_type < 0 {
        return 0.0;
    }
    let base = HAND_TYPE_BONUSES.get(hand_type as usize).copied().unwrap_or(0.0);
    let ante_mult = 1.0 + (ante - 1) as f64 * 0.1;
    base * ante_mult
}

pub fn play_reward(score_gained: i64, required: i64, hand_type: i64, ante: i64, plays_left: i64) -> f64 {
    let base_play_bonus = 0.02;
    if required <= 0 {
        return base_play_bonus;
    }
    let expected_per_play = required as f64 / 4.0;
    let low_score_penalty;
    if score_gained <= 0 {
        return -0.03;
    } else if (score_gained as f64) < expected_per_play * 0.3 {
        low_score_penalty = -0.02;
    } else if (score_gained as f64) < expected_per_play * 0.5 {
        low_score_penalty = -0.01;
    } else {
        low_score_penalty = 0.0;
    }
    let ratio = score_gained as f64 / required as f64;
    let progress_reward = if ratio >= 1.0 {
        0.12 + 0.05 * (ratio - 1.0).ln_1p()
    } else {
        ratio * 0.12
    };
    let type_bonus = hand_type_bonus(hand_type, ante);
    let efficiency_bonus = if ratio >= 1.0 && plays_left >= 2 { 0.02 * (plays_left - 1) as f64 } else { 0.0 };
    let reward = base_play_bonus + progress_reward + type_bonus + low_score_penalty + efficiency_bonus;
    clamp(reward, -0.10, 0.30)
}

pub fn discard_reward(cards_discarded: i64, _discards_left: i64) -> f64 {
    if cards_discarded == 0 {
        -0.05
    } else {
        -0.02
    }
}

pub fn blind_clear_reward(plays_left: i64, blind_type: i64, ante: i64) -> f64 {
    let base = match blind_type {
        BLIND_SMALL => 0.20,
        BLIND_BIG => 0.30,
        BLIND_BOSS => 1.20,
        _ => 0.20,
    };
    let boss_bonus = if blind_type == BLIND_BOSS { 0.10 } else { 0.0 };
    let efficiency = plays_left as f64 * 0.02;
    let ante_mult = 1.0 + (ante - 1) as f64 * 0.20;
    clamp((base + boss_bonus + efficiency) * ante_mult, 0.20, 2.50)
}

pub fn ante_progress_reward(old_ante: i64, new_ante: i64) -> f64 {
    let ante_value = |a: i64| if a < 1 { 0.0 } else { 0.12 * (a * a) as f64 + 0.08 * a as f64 };
    let base_reward = ante_value(new_ante) - ante_value(old_ante);
    let mut milestone = 0.0;
    if old_ante < 3 && 3 <= new_ante {
        milestone += 0.3;
    }
    if old_ante < 4 && 4 <= new_ante {
        milestone += 0.4;
    }
    if old_ante < 5 && 5 <= new_ante {
        milestone += 0.5;
    }
    if old_ante < 7 && 7 <= new_ante {
        milestone += 0.8;
    }
    base_reward + milestone
}

pub fn game_end_reward(game_end: i64, ante: i64) -> f64 {
    game_end_reward_cfg(game_end, ante, &RewardConfig::default())
}

pub fn game_end_reward_cfg(game_end: i64, ante: i64, c: &RewardConfig) -> f64 {
    if game_end == GAME_END_WIN {
        c.win_reward
    } else if game_end == GAME_END_LOSE {
        let progress = ante as f64 / 8.0;
        c.lose_base + c.lose_progress * progress
    } else {
        0.0
    }
}

pub fn money_reward(money: i64, ante: i64) -> f64 {
    // Python: interest_tier = clamp(int(money / 5), 0, 5)  —— int() 向零截斷
    let raw = (money as f64 / 5.0).trunc() as i64;
    let interest_tier = 0.max(5.min(raw));
    let base_interest = interest_tier as f64 * 0.025;
    let next_threshold = (interest_tier + 1) * 5;
    let gap_to_next = 0.max(next_threshold - money);
    let threshold_bonus = if interest_tier < 5 && gap_to_next <= 2 { 0.015 } else { 0.0 };
    let stage_weight = match ante {
        1 | 2 => 1.4,
        3 | 4 => 1.1,
        5 | 6 => 0.8,
        7 | 8 => 0.5,
        _ => 1.0,
    };
    ((base_interest + threshold_bonus) * stage_weight).min(0.2)
}

fn smooth_economic_penalty(cost_ratio: f64) -> f64 {
    if cost_ratio <= 0.0 {
        0.0
    } else {
        0.05 * (cost_ratio * 3.0).ln_1p()
    }
}

fn estimate_joker_rarity_from_cost(cost: i64) -> i64 {
    if cost <= 4 {
        1
    } else if cost <= 6 {
        2
    } else if cost <= 8 {
        3
    } else {
        4
    }
}

fn rarity_value(r: i64) -> f64 {
    match r {
        1 => 0.08,
        2 => 0.15,
        3 => 0.25,
        4 => 0.40,
        _ => 0.1,
    }
}

fn estimate_joker_value(cost: i64) -> f64 {
    let base_value = rarity_value(estimate_joker_rarity_from_cost(cost));
    let cost_bonus = if cost > 4 { ((cost - 4) as f64 * 0.01).min(0.05) } else { 0.0 };
    base_value + cost_bonus
}

/// 0.6 shop_fix 用的 xMult Joker（JokerId 編號）：效果是乘算 Mult 的 Joker（固定、條件或累積型）
pub const XMULT_JOKER_IDS_06: [i64; 35] = [
    21, 22, 23, 27, 54, 64, 68, 69, 74, 77, 83, 93, 97, 99, 100, 101, 109, 110, 111, 112, 113, 114, 115, 116, 118,
    120, 121, 122, 125, 129, 130, 142, 143, 152, 159,
];

pub fn is_xmult_joker_06(id: i64) -> bool {
    XMULT_JOKER_IDS_06.contains(&id)
}

/// xmult：買到的是 xMult Joker（只有 shop_fix 打開時會是 true），價值 ×2
#[allow(clippy::too_many_arguments)]
pub fn joker_buy_reward(cost: i64, money_before: i64, ante: i64, before: i64, after: i64, slot_limit: i64, xmult: bool) -> f64 {
    if after <= before {
        return 0.0;
    }
    let mut joker_value = estimate_joker_value(cost);
    if xmult {
        joker_value *= 2.0;
    }
    if ante <= 3 && after == 1 {
        joker_value *= 1.5;
    } else if ante <= 3 && after == 2 {
        joker_value *= 3.0;
    } else if ante <= 4 && after == 3 {
        joker_value *= 2.5;
    } else if ante <= 4 && after <= 4 {
        joker_value *= 1.5;
    }
    let (economic_penalty, interest_loss) = if ante <= 3 {
        (0.0, 0.0)
    } else {
        let cost_ratio = if money_before > 0 { (cost as f64 / money_before as f64).min(1.0) } else { 1.0 };
        let ep = smooth_economic_penalty(cost_ratio);
        let money_after = money_before - cost;
        let ib = floordiv(money_before, 5).min(5);
        let ia = floordiv(money_after, 5).min(5);
        let il = if ia < ib { 0.02 * (ib - ia) as f64 } else { 0.0 };
        (ep, il)
    };
    let stage_mult = stage_weight_early(ante);
    let slot_ratio = after as f64 / slot_limit as f64;
    let slot_penalty = if slot_ratio > 0.8 { 0.03 * slot_ratio } else { 0.0 };
    let reward = joker_value * stage_mult - economic_penalty - interest_loss - slot_penalty;
    clamp(reward, -0.3, 0.8)
}

pub fn skip_blind_reward_v2(blind_type: i64, ante: i64, tag_id: i64, shop_quality: f64, joker_count: i64, money: i64) -> f64 {
    let base_cost = match blind_type {
        BLIND_SMALL => 0.18,
        BLIND_BIG => 0.25,
        BLIND_BOSS => 2.0,
        _ => 0.18,
    };
    let context_mult = if joker_count >= 4 && money < 4 {
        1.3
    } else if joker_count <= 1 {
        0.5
    } else if joker_count <= 2 && money >= 5 {
        0.7
    } else {
        1.0
    };
    let can_afford = if money >= 5 { 1.0 } else { 0.3 };
    let shop_factor = shop_quality * (1.0 - joker_count as f64 / 5.0) * can_afford;
    let dynamic_cost = base_cost + shop_factor * 0.15;
    let risk_premium = if joker_count <= 1 {
        0.25
    } else if joker_count <= 2 {
        0.15
    } else if joker_count <= 3 {
        0.08
    } else if joker_count >= 5 {
        0.0
    } else {
        0.05
    };
    let ante_factor = match ante {
        1 => 0.9,
        2 => 0.95,
        3 | 4 => 1.0,
        5 => 0.9,
        6 => 0.8,
        7 => 0.6,
        8 => 0.4,
        _ => 0.8,
    };
    let tag_value = if (0..24).contains(&tag_id) { TAG_VALUES[tag_id as usize] } else { avg_tag_value() };
    let reward = (tag_value * context_mult * ante_factor) - dynamic_cost - risk_premium;
    clamp(reward, -0.25, 0.30)
}

/// rich_fix：shop_fix 打開時傳 true；錢 > $25（已超過利息上限）時不扣基礎懲罰與飽和懲罰
#[allow(clippy::too_many_arguments)]
pub fn reroll_reward_v2(
    reroll_cost: i64,
    money_before: i64,
    ante: i64,
    shop_quality: f64,
    joker_count: i64,
    joker_slot_limit: i64,
    reroll_count: i64,
    rich_fix: bool,
) -> f64 {
    if money_before <= 0 {
        return -0.1;
    }
    let cost_ratio = (reroll_cost as f64 / money_before as f64).min(1.0);
    let money_after = money_before - reroll_cost;
    let ib = floordiv(money_before, 5).min(5);
    let ia = floordiv(money_after, 5).min(5);
    let interest_loss_penalty = if ia < ib { 0.03 * (ib - ia) as f64 } else { 0.0 };
    let exploration = ante <= 3 && joker_count <= 2;
    let rich = rich_fix && money_before > 25;
    let mut base_reward = if exploration {
        let quality_factor = (0.5 - shop_quality) * 0.08;
        0.01 + quality_factor
    } else if rich {
        (shop_quality - 0.5) * 0.04
    } else {
        let quality_penalty = (shop_quality - 0.5) * 0.04;
        -0.02 - cost_ratio * 0.03 + quality_penalty
    };
    let saturation = joker_count as f64 / joker_slot_limit.max(1) as f64;
    if saturation >= 0.8 && !rich {
        base_reward -= 0.02;
    }
    if reroll_count >= 3 {
        base_reward -= 0.03 * (reroll_count - 2) as f64;
    }
    if reroll_count >= 5 {
        base_reward -= 0.05;
    }
    let final_reward = base_reward * stage_weight_early(ante) - interest_loss_penalty;
    clamp(final_reward, -0.15, 0.05)
}

pub fn sell_joker_reward(money_gained: i64, ante: i64, before: i64, slot_limit: i64, sold_id: i64) -> f64 {
    if before <= 1 {
        return -0.5;
    }
    if before <= 2 {
        return -0.3;
    }
    if before <= 3 && ante <= 3 {
        return -0.2;
    }
    let slot_bonus = if before >= slot_limit {
        0.05
    } else if before >= slot_limit - 1 {
        0.0
    } else {
        -0.08
    };
    let money_value = (money_gained as f64 / 20.0).min(0.05);
    let loss_penalty = if sold_id >= 0 {
        rarity_value(estimate_joker_rarity_from_cost(money_gained * 2)).max(0.0) * 1.5
    } else {
        0.12
    };
    let stage_mult = if ante <= 2 {
        1.5
    } else if ante <= 4 {
        1.2
    } else {
        1.0
    };
    clamp((slot_bonus + money_value - loss_penalty) * stage_mult, -0.5, 0.1)
}

pub fn joker_holding_bonus(joker_count: i64, ante: i64) -> f64 {
    if joker_count == 0 {
        return if ante <= 2 { -0.08 } else { -0.05 };
    }
    let base_bonus = joker_count as f64 * 0.015;
    let stage_mult = if ante <= 2 {
        1.5
    } else if ante <= 4 {
        1.2
    } else {
        1.0
    };
    (base_bonus * stage_mult).min(0.08)
}

pub fn joker_shortage_penalty(joker_count: i64, ante: i64) -> f64 {
    let required = match ante {
        1 => 1,
        2 => 2,
        3..=8 => 3,
        _ => 2,
    };
    let shortage = 0.max(required - joker_count);
    if shortage == 0 {
        0.0
    } else {
        -0.03 * shortage as f64
    }
}

fn joker_contribution_reward(i: &StepInfo) -> f64 {
    if i.score_delta <= 0 {
        return 0.0;
    }
    let c = 0.2 * i.joker_chip_contrib + 0.3 * i.joker_mult_contrib + 0.5 * i.joker_xmult_contrib;
    c * 0.08
}

fn score_efficiency_reward(i: &StepInfo) -> f64 {
    if i.score_delta <= 0 || i.blind_target <= 0 {
        return 0.0;
    }
    if i.score_efficiency <= 1.0 {
        return 0.0;
    }
    (i.score_efficiency - 1.0).min(1.0) * 0.06
}

pub fn boss_clear_difficulty_bonus(boss_id: i64, plays_left: i64) -> f64 {
    if boss_id < 0 {
        return 0.0;
    }
    let difficulty = BOSS_DIFFICULTY.get(boss_id as usize).copied().unwrap_or(1.0);
    if difficulty <= 0.8 {
        return 0.0;
    }
    let base_bonus = (difficulty - 0.8) * 0.2;
    let efficiency_mult = 1.0 + plays_left as f64 * 0.05;
    clamp(base_bonus * efficiency_mult, 0.0, 0.15)
}

pub fn consumable_use_reward(ante: i64, consumable_id: i64) -> f64 {
    let base_value = if consumable_id < 0 {
        0.12
    } else if consumable_id < 22 {
        0.10
    } else if consumable_id < 22 + 12 {
        0.12
    } else {
        0.18
    };
    clamp(base_value * stage_weight_late(ante), 0.0, 0.25)
}

pub fn voucher_buy_reward(cost: i64, money_before: i64, ante: i64) -> f64 {
    let cost_ratio = if money_before > 0 { (cost as f64 / money_before as f64).min(1.0) } else { 1.0 };
    let economic_penalty = smooth_economic_penalty(cost_ratio) * 1.2;
    let stage_mult = match ante {
        1 | 2 => 1.4,
        3 | 4 => 1.2,
        5 | 6 => 1.0,
        7 | 8 => 0.7,
        _ => 1.0,
    };
    clamp(0.15 * stage_mult - economic_penalty, -0.25, 0.3)
}

// ============================================================================
// BuildTracker / RewardCalculator
// ============================================================================
#[derive(Clone, Debug, Default)]
pub struct BuildTracker {
    pub counts: [i64; 3],
    pub total_hands: i64,
}

impl BuildTracker {
    pub fn record_hand(&mut self, hand: i64) {
        self.total_hands += 1;
        for b in 0..3 {
            if in_build(b, hand) {
                self.counts[b] += 1;
            }
        }
    }

    fn weights(&self) -> [f64; 3] {
        if self.total_hands == 0 {
            return [1.0 / 3.0; 3];
        }
        let t = self.total_hands as f64;
        [self.counts[0] as f64 / t, self.counts[1] as f64 / t, self.counts[2] as f64 / t]
    }

    pub fn dominant(&self) -> Option<usize> {
        if self.total_hands < 5 {
            return None;
        }
        let w = self.weights();
        // Python max(..., key=weight) 在平手時回傳第一個
        let mut best = 0;
        for b in 1..3 {
            if w[b] > w[best] {
                best = b;
            }
        }
        if w[best] >= 0.6 {
            Some(best)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct RewardCalculator {
    prev: Option<StepInfo>,
    pub build: BuildTracker,
    prev_hand_type: i64,
    consecutive_discards: i64,
    prev_flush: f64,
    prev_straight: f64,
    prev_pairs: f64,
    pub config: RewardConfig,
    /// 位勢塑形：這局過掉或跳過的 Blind 數，與上一步的 Φ
    pot_blinds: f64,
    pot_prev: f64,
}

impl Default for RewardCalculator {
    fn default() -> Self {
        Self {
            prev: None,
            build: BuildTracker::default(),
            prev_hand_type: -1,
            consecutive_discards: 0,
            prev_flush: 0.0,
            prev_straight: 0.0,
            prev_pairs: 0.0,
            config: RewardConfig::default(),
            pot_blinds: 0.0,
            pot_prev: 0.0,
        }
    }
}

/// 位勢 Φ（不含倍率）：過掉或跳過的 Blind 數 + Blind 中的分數進度（最多 1）；終局是 0
pub fn progress_potential(blinds: f64, info: &StepInfo) -> f64 {
    if info.game_end != GAME_END_NONE {
        return 0.0;
    }
    let frac = if info.stage == STAGE_BLIND && info.blind_target > 0 {
        (info.chips as f64 / info.blind_target as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    blinds + frac
}

impl RewardCalculator {
    pub fn with_config(config: RewardConfig) -> Self {
        Self { config, ..Self::default() }
    }

    /// 新的一局：清掉所有追蹤狀態，保留獎勵設定
    pub fn reset(&mut self) {
        *self = Self::with_config(self.config);
    }

    fn clear_discard_tracking(&mut self) {
        self.consecutive_discards = 0;
        self.prev_hand_type = -1;
        self.prev_flush = 0.0;
        self.prev_straight = 0.0;
        self.prev_pairs = 0.0;
    }

    pub fn calculate(&mut self, info: &StepInfo) -> f64 {
        let prev = self.prev;
        let mut reward = 0.0f64;
        let at = info.last_action_type;
        let c = self.config;

        if info.game_end != GAME_END_NONE {
            reward += game_end_reward_cfg(info.game_end, info.ante, &c);
        } else if info.blind_cleared {
            if at == ACTION_PLAY && info.hand_type >= 0 {
                self.build.record_hand(info.hand_type);
            }
            reward += c.s(S_BLIND_CLEAR) * blind_clear_reward(info.plays_left, info.blind_type, info.ante);
            if info.blind_type == BLIND_BOSS {
                reward += c.s(S_BLIND_CLEAR) * boss_clear_difficulty_bonus(info.boss_blind_id, info.plays_left);
            }
            if info.blind_type == BLIND_BIG {
                if info.money >= 10 {
                    reward += c.s(S_BLIND_CLEAR) * 0.08;
                } else if info.money >= 6 {
                    reward += c.s(S_BLIND_CLEAR) * 0.04;
                }
            }
            self.clear_discard_tracking();
        } else if at == ACTION_PLAY {
            let mut play_total = 0.0f64;
            if info.score_delta > 0 {
                play_total += play_reward(info.score_delta, info.blind_target, info.hand_type, info.ante, info.plays_left);
            }
            if let Some(p) = prev {
                let total_plays = 1.max(p.plays_left + 1);
                play_total += blind_progress_signal(p.chips, info.chips, info.blind_target, info.plays_left, total_plays);
            }
            if info.hand_type >= 0 {
                self.build.record_hand(info.hand_type);
            }
            play_total += joker_contribution_reward(info);
            play_total += score_efficiency_reward(info);
            if let Some(d) = self.build.dominant() {
                if info.hand_type >= 0 && in_build(d, info.hand_type) {
                    play_total += 0.03;
                    if info.hand_type >= HAND_STRAIGHT_FLUSH {
                        play_total += 0.02;
                    }
                }
            }
            reward += c.s(S_PLAY) * play_total.min(0.5);
            self.clear_discard_tracking();
        } else if at == ACTION_DISCARD {
            reward += c.s(S_DISCARD) * discard_reward(info.cards_discarded, info.discards_left);
            self.consecutive_discards += 1;
            if self.prev_hand_type < 0 {
                if let Some(p) = prev {
                    self.prev_hand_type = p.hand_type;
                    self.prev_flush = p.flush_potential;
                    self.prev_straight = p.straight_potential;
                    self.prev_pairs = p.pairs_potential;
                }
            }
            if self.consecutive_discards <= 2 {
                let new_hand = if info.hand_type >= 0 { info.hand_type } else { self.prev_hand_type };
                reward += c.s(S_DISCARD) * hand_setup_reward(self.prev_hand_type, new_hand, info.cards_discarded > 0);
                reward += c.s(S_DISCARD) * potential_change_reward(
                    self.prev_flush,
                    self.prev_straight,
                    self.prev_pairs,
                    info.flush_potential,
                    info.straight_potential,
                    info.pairs_potential,
                );
            } else {
                reward -= c.s(S_DISCARD) * (0.02 * (self.consecutive_discards - 2) as f64);
            }
            self.prev_hand_type = info.hand_type;
            self.prev_flush = info.flush_potential;
            self.prev_straight = info.straight_potential;
            self.prev_pairs = info.pairs_potential;
        } else if at == ACTION_BUY_JOKER {
            if let Some(p) = prev {
                // 0.3.1：用 shop_item_bought 判斷買到了沒有（免費的 Joker / 卡包也算買到）；
                // -1 是沒有這個欄位的舊引擎，沿用「錢變少」的舊判斷
                // （Joker 數增加在下面另外檢查）
                let joker_bought = if info.shop_item_bought >= 0 {
                    info.shop_item_bought == 1
                } else {
                    info.money_delta < 0
                };
                if info.shop_item_bought == 2 || info.shop_item_bought == 3 {
                    // 消耗品 / 撲克牌：買到了就不算失敗（不加購買獎勵）
                } else if joker_bought && info.joker_count > p.joker_count {
                    reward += c.s(S_SHOP) * joker_buy_reward(
                        info.last_action_cost,
                        p.money,
                        info.ante,
                        p.joker_count,
                        info.joker_count,
                        info.joker_slot_limit,
                        c.shop_fix && is_xmult_joker_06(info.joker_bought_id),
                    );
                } else if info.joker_count <= p.joker_count {
                    reward -= c.s(S_SHOP) * 0.05;
                }
            }
        } else if at == ACTION_SELL_JOKER {
            if let Some(p) = prev {
                let mut r = sell_joker_reward(info.money_delta, info.ante, p.joker_count, info.joker_slot_limit, info.joker_sold_id);
                // 0.6 shop_fix：Ante ≥ 3 滿槽時換卡不扣分
                if c.shop_fix && info.ante >= 3 && p.joker_count >= info.joker_slot_limit {
                    r = r.max(0.0);
                }
                reward += c.s(S_SHOP) * r;
            }
        } else if at == ACTION_REROLL {
            let money_before = prev.map(|p| p.money).unwrap_or(info.money);
            reward += c.s(S_SHOP) * reroll_reward_v2(
                info.last_action_cost,
                money_before,
                info.ante,
                info.shop_quality_score,
                info.joker_count,
                info.joker_slot_limit,
                info.reroll_count_this_shop,
                c.shop_fix,
            );
        } else if at == ACTION_SKIP_BLIND {
            reward += c.s(S_SKIP) * skip_blind_reward_v2(
                info.blind_type,
                info.ante,
                info.tag_id,
                info.shop_quality_score,
                info.joker_count,
                info.money,
            );
        } else if at == ACTION_USE_CONSUMABLE {
            reward += c.s(S_CONSUMABLE) * consumable_use_reward(info.ante, info.consumable_id);
        } else if at == ACTION_BUY_VOUCHER {
            if prev.is_some() && info.last_action_cost > 0 && info.money_delta < 0 {
                reward += c.s(S_SHOP) * voucher_buy_reward(info.last_action_cost, prev.unwrap().money, info.ante);
            } else if info.last_action_cost == 0 {
                reward -= c.s(S_SHOP) * 0.05;
            }
        } else if at == ACTION_BUY_PACK {
            let (bought, failed) = if info.shop_item_bought >= 0 {
                (info.shop_item_bought == 4, info.shop_item_bought == 0)
            } else {
                (info.last_action_cost > 0 && info.money_delta < 0, info.last_action_cost == 0)
            };
            if bought {
                reward += c.s(S_SHOP) * 0.05;
            } else if failed {
                reward -= c.s(S_SHOP) * 0.03;
            }
        } else if at == ACTION_CASH_OUT {
            reward += c.s(S_CASH_OUT) * money_reward(info.money, info.ante);
            reward += c.s(S_CASH_OUT) * joker_holding_bonus(info.joker_count, info.ante);
            if info.joker_count >= 3 {
                if self.build.dominant().is_some() {
                    let w = self.build.weights();
                    let max_w = w[0].max(w[1]).max(w[2]);
                    let synergy = 0.02 * 3.min(info.joker_count - 2) as f64 * max_w;
                    reward += c.s(S_CASH_OUT) * clamp(synergy, 0.0, 0.08);
                }
            }
        } else if at == ACTION_SELECT {
            if self.consecutive_discards == 0 && info.hand_type >= 0 {
                self.prev_hand_type = info.hand_type;
                self.prev_flush = info.flush_potential;
                self.prev_straight = info.straight_potential;
                self.prev_pairs = info.pairs_potential;
            }
        } else if at == ACTION_NEXT_ROUND {
            if let Some(p) = prev {
                if info.ante > p.ante {
                    reward += c.s(S_ANTE) * ante_progress_reward(p.ante, info.ante);
                }
                if p.stage == STAGE_SHOP {
                    reward += c.s(S_SHORTAGE) * (3.0 * joker_shortage_penalty(info.joker_count, p.ante));
                }
            }
        }

        if (at == ACTION_DISCARD || at == ACTION_PLAY)
            && info.score_delta == 0
            && info.money_delta == 0
            && info.cards_played == 0
            && info.cards_discarded == 0
            && !info.blind_cleared
            && info.game_end == GAME_END_NONE
        {
            reward -= c.s(S_IDLE) * 0.03;
        } else if at == ACTION_SELECT
            && prev.map(|p| p.last_action_type == ACTION_SELECT && p.hand_type == info.hand_type).unwrap_or(false)
            && info.game_end == GAME_END_NONE
        {
            reward -= c.s(S_IDLE) * 0.03;
        }

        if info.stage == STAGE_BLIND && info.blind_type == BLIND_BOSS && (at == ACTION_PLAY || at == ACTION_DISCARD) {
            reward += c.s(S_BOSS_TIE) * 0.0001;
        }

        if c.potential != 0.0 {
            if info.game_end == GAME_END_NONE
                && (info.blind_cleared || (at == ACTION_SKIP_BLIND && info.tag_id >= 0))
            {
                self.pot_blinds += 1.0;
            }
            let phi = c.potential * progress_potential(self.pot_blinds, info);
            reward += c.potential_gamma * phi - self.pot_prev;
            self.pot_prev = phi;
        }

        self.prev = Some(*info);
        reward
    }
}
