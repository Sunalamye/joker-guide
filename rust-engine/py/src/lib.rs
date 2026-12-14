//! joker_core：Joker Guide 遊戲引擎的 PyO3 同行程批次介面
//!
//! 取代 gRPC + 逐環境 Python 迴圈：一次呼叫推進 N 個環境（rayon 平行、釋放 GIL），
//! 觀測 / mask / info 直接寫進 numpy 陣列。遊戲邏輯與 EnvInfo 組裝和 gRPC 服務共用同一份程式碼
//! （joker_env::service::{execute_step_logic, info::step_env_info}）。

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use joker_env::game::{
    BlindType, DeckType, Stage, Stake, ACTION_MASK_SIZE, ACTION_TYPE_CASH_OUT,
    ACTION_TYPE_SELECT_BLIND, MAX_STEPS, OBS_SIZE,
};
use joker_env::reward::{RewardCalculator as RustReward, RewardConfig, StepInfo};
use pyo3::types::PyDict;
use joker_env::proto::EnvInfo;
use joker_env::service::action_mask::write_action_mask_bool;
use joker_env::service::info::{reset_env_info, step_env_info_fast};
use joker_env::service::observation::{write_compact_observation, COMPACT_OBS_SIZE};
use joker_env::service::step::can_reroll_boss;
use joker_env::service::{execute_step_logic, observation_from_state, EnvState};

mod training_events;
use training_events::{event_rows, state_key, DecisionEvent, EVENT_FIELDS, KE};

const OBS: usize = OBS_SIZE as usize;
const MASK: usize = ACTION_MASK_SIZE as usize;

/// EnvInfo 整數欄位（順序即 info_i 的欄位順序；blind_cleared 以 0/1 表示）
const INT_FIELDS: [&str; 28] = [
    "episode_step", "chips", "mult", "blind_target", "ante", "stage", "blind_type", "plays_left",
    "discards_left", "money", "score_delta", "money_delta", "last_action_type", "last_action_cost",
    "joker_count", "joker_slot_limit", "game_end", "blind_cleared", "cards_played", "cards_discarded",
    "hand_type", "tag_id", "consumable_id", "joker_sold_id", "best_shop_joker_cost", "boss_blind_id",
    "shop_item_bought", "joker_bought_id",
];
/// EnvInfo 浮點欄位
const FLOAT_FIELDS: [&str; 9] = [
    "flush_potential", "straight_potential", "pairs_potential", "joker_chip_contrib", "joker_mult_contrib",
    "joker_xmult_contrib", "score_efficiency", "shop_quality_score", "reroll_count_this_shop",
];
const KI: usize = INT_FIELDS.len();
const KF: usize = FLOAT_FIELDS.len();


fn write_info(i: &EnvInfo, ints: &mut [i64], floats: &mut [f32]) {
    let v: [i64; KI] = [
        i.episode_step as i64, i.chips, i.mult, i.blind_target, i.ante as i64, i.stage as i64,
        i.blind_type as i64, i.plays_left as i64, i.discards_left as i64, i.money as i64, i.score_delta,
        i.money_delta as i64, i.last_action_type as i64, i.last_action_cost as i64, i.joker_count as i64,
        i.joker_slot_limit as i64, i.game_end as i64, i.blind_cleared as i64, i.cards_played as i64,
        i.cards_discarded as i64, i.hand_type as i64, i.tag_id as i64, i.consumable_id as i64,
        i.joker_sold_id as i64, i.best_shop_joker_cost as i64, i.boss_blind_id as i64,
        i.shop_item_bought as i64, i.joker_bought_id as i64,
    ];
    ints.copy_from_slice(&v);
    let f: [f32; KF] = [
        i.flush_potential, i.straight_potential, i.pairs_potential, i.joker_chip_contrib,
        i.joker_mult_contrib, i.joker_xmult_contrib, i.score_efficiency, i.shop_quality_score,
        i.reroll_count_this_shop as f32,
    ];
    floats.copy_from_slice(&f);
}

/// EnvInfo → reward StepInfo（float 欄位以 f32→f64 轉換，與 Python 讀 protobuf float 相同）
fn step_info(i: &EnvInfo) -> StepInfo {
    StepInfo {
        episode_step: i.episode_step as i64,
        chips: i.chips,
        blind_target: i.blind_target,
        ante: i.ante as i64,
        stage: i.stage as i64,
        blind_type: i.blind_type as i64,
        plays_left: i.plays_left as i64,
        discards_left: i.discards_left as i64,
        money: i.money as i64,
        score_delta: i.score_delta,
        money_delta: i.money_delta as i64,
        last_action_type: i.last_action_type as i64,
        last_action_cost: i.last_action_cost as i64,
        joker_count: i.joker_count as i64,
        joker_slot_limit: i.joker_slot_limit as i64,
        game_end: i.game_end as i64,
        blind_cleared: i.blind_cleared,
        cards_played: i.cards_played as i64,
        cards_discarded: i.cards_discarded as i64,
        hand_type: i.hand_type as i64,
        tag_id: i.tag_id as i64,
        consumable_id: i.consumable_id as i64,
        joker_sold_id: i.joker_sold_id as i64,
        best_shop_joker_cost: i.best_shop_joker_cost as i64,
        flush_potential: i.flush_potential as f64,
        straight_potential: i.straight_potential as f64,
        pairs_potential: i.pairs_potential as f64,
        joker_chip_contrib: i.joker_chip_contrib as f64,
        joker_mult_contrib: i.joker_mult_contrib as f64,
        joker_xmult_contrib: i.joker_xmult_contrib as f64,
        score_efficiency: i.score_efficiency as f64,
        boss_blind_id: i.boss_blind_id as i64,
        shop_quality_score: i.shop_quality_score as f64,
        reroll_count_this_shop: i.reroll_count_this_shop as i64,
        shop_item_bought: i.shop_item_bought as i64,
        joker_bought_id: i.joker_bought_id as i64,
    }
}

/// 每個環境的 Rust 端附屬狀態：獎勵計算器 + episode 統計
#[derive(Clone, Default)]
struct Track {
    reward: RustReward,
    ep_ret: f64,
    ep_len: i64,
    episode_sequence: i64,
    /// Monotonic within an episode, even when a voucher decreases the Ante.
    blind_instance: i64,
}

impl Track {
    fn with_config(c: RewardConfig) -> Self {
        Track { reward: RustReward::with_config(c), ..Track::default() }
    }
}

fn parse_reward_config(text: Option<&str>) -> PyResult<RewardConfig> {
    match text {
        None => Ok(RewardConfig::default()),
        Some(t) => RewardConfig::from_json(t).map_err(pyo3::exceptions::PyValueError::new_err),
    }
}

fn write_obs(state: &EnvState, done: bool, obs: &mut [f32], mask: &mut [bool]) {
    if obs.len() == COMPACT_OBS_SIZE {
        write_compact_observation(state, obs); // 直接寫緊湊觀測，不建 1654 維中間向量
    } else {
        obs.copy_from_slice(&observation_from_state(state).data);
    }
    write_action_mask_bool(state, done, mask); // 0.10：零配置直接寫 bool slice
}

#[pyclass]
struct BatchEnv {
    states: Vec<EnvState>,
    tracks: Vec<Track>,
    rng: Option<StdRng>,
    width: usize, // 觀測寬度：OBS（完整 one-hot）或 COMPACT_OBS_SIZE
    reward_cfg: RewardConfig,
    setup: Setup,
    start: StartControl,
}

/// 新局從哪裡開始（方法篩選用；預設 Fresh = 與原本完全相同）。只影響訓練用的 step_fast_into 自動重開；
/// 評估（JG-Eval）照常從 Ante 1 開局。
/// - archive（Go-Explore）：環境進入 Ante ≥ min_ante 的 Blind 時，以 store_p 的機率把狀態存檔；新局以 restart_p
///   的機率改從存檔接著玩（重設 RNG，未來不同）。by_level 時依 Ante 分桶、先均勻挑一個 Ante 再挑存檔（多層分裂）。
/// - plr（Prioritized Level Replay）：以 rho 的機率重玩分數高的開局種子（分數 = 該種子最近一局回報與平均的差距）。
/// - reuse（共同隨機數 CRN）：每個開局種子連續用 reuse 次。
#[derive(Default)]
struct StartControl {
    mode: String,
    store_p: f64,
    restart_p: f64,
    min_ante: i32,
    capacity: usize,
    by_level: bool,
    archive: Vec<Vec<EnvState>>, // 依 Ante 分桶（by_level 關閉時只用第 0 桶）
    last_key: Vec<(i32, i32)>,   // 每個環境上次看到的 (Ante, Blind 類型)，用來偵測「剛進入」
    rho: f64,
    plr_seeds: Vec<(u64, f64)>, // (種子, 分數)
    plr_cap: usize,
    ep_seed: Vec<u64>,
    mean_ret: f64,
    reuse: u32,
    reuse_seed: u64,
    reuse_left: u32,
    rng: Option<StdRng>,
    restarts: u64,
}

/// 每局的牌組與難度；預設（Standard + White）走 EnvState::new，與舊版逐位元相同
#[derive(Clone, Copy)]
struct Setup {
    deck: DeckType,
    stake: Stake,
    endless: bool,
    smart_tarot: bool,
    /// 0.10：自動推進確定性強制過渡（PostBlind -> CASH_OUT、無 Boss Reroll 時的 Boss PreBlind -> SELECT_BLIND）
    auto_forced: bool,
}

impl Setup {
    fn new_state(&self, seed: u64) -> EnvState {
        let mut s = if self.endless {
            EnvState::new_endless_with_config(seed, self.deck, self.stake)
        } else if self.deck == DeckType::Red && self.stake == Stake::White {
            EnvState::new(seed)
        } else {
            EnvState::new_with_config(seed, self.deck, self.stake)
        };
        if self.smart_tarot {
            s.smart_consumable_target = true;
        }
        s
    }
}

/// 名稱比對：忽略大小寫、空白、底線與結尾的 "deck" / "stake"（"red"、"Red Deck"、"red_deck" 都可）
fn norm_name(s: &str, suffix: &str) -> String {
    let n: String = s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
    n.strip_suffix(suffix).map(str::to_string).unwrap_or(n)
}

fn parse_setup(deck: &str, stake: &str, endless: bool, smart_tarot: bool, auto_forced: bool) -> PyResult<Setup> {
    // "standard"：舊版的自創牌組，0.3 版起對應遊戲的預設 Red Deck
    let mut want_deck = norm_name(deck, "deck");
    if want_deck == "standard" {
        want_deck = "red".to_string();
    }
    let deck_t = DeckType::all()
        .iter()
        .copied()
        .find(|d| norm_name(d.name(), "deck") == want_deck)
        .ok_or_else(|| {
            let names: Vec<String> = DeckType::all().iter().map(|d| norm_name(d.name(), "deck")).collect();
            pyo3::exceptions::PyValueError::new_err(format!("unknown deck {deck:?}; expected one of {names:?}"))
        })?;
    let want_stake = norm_name(stake, "stake");
    let stake_t = Stake::all()
        .iter()
        .copied()
        .find(|s| norm_name(s.name(), "stake") == want_stake)
        .ok_or_else(|| {
            let names: Vec<String> = Stake::all().iter().map(|s| norm_name(s.name(), "stake")).collect();
            pyo3::exceptions::PyValueError::new_err(format!("unknown stake {stake:?}; expected one of {names:?}"))
        })?;
    Ok(Setup { deck: deck_t, stake: stake_t, endless, smart_tarot, auto_forced })
}

/// 單一環境一步的完整結果（在 rayon 工作執行緒內產生）
struct StepOut {
    reward: f32,
    done: bool,
    truncated: bool,
    finished: Option<[f64; 4]>, // (return, length, final ante, win)
    /// 結束那一局的最後觀測（只在 done 時配置，寬度與 `o` 相同）
    terminal: Option<Vec<f32>>,
}

/// `info_out`：要回傳 EnvInfo 的路徑才給（fast path 不需要，省掉每步的寫入）
#[allow(clippy::too_many_arguments)]
fn step_one(
    st: &mut EnvState,
    tr: &mut Track,
    setup: Setup,
    a_type: i32,
    a_id: u32,
    seed: u64,
    o: &mut [f32],
    m: &mut [bool],
    info_out: Option<(&mut [i64], &mut [f32])>,
    event_out: Option<&mut [i64]>,
) -> StepOut {
    let mut event = event_out.as_ref().map(|_| DecisionEvent::before(st, tr, a_type, a_id));
    let need_full_info = info_out.is_some();
    let cfg = &tr.reward.config;
    // scale[2] = discard, scale[3] = shop, scale[4] = skip_blind（見 reward.rs S_DISCARD/S_SHOP/S_SKIP）
    let need_hand_pot = need_full_info || cfg.scale[2] != 0.0;
    let need_shop_qual = need_full_info || cfg.scale[3] != 0.0 || cfg.scale[4] != 0.0;
    let before = if event.is_some() { state_key(st) } else { [0; 3] };
    let before_stage = st.stage;
    let before_blind_instance = tr.blind_instance;
    let mut result = execute_step_logic(st, a_type, a_id, &[]);
    if before_stage != Stage::Blind && st.stage == Stage::Blind { tr.blind_instance += 1; }
    if let Some(ev) = &mut event { ev.record(before, st, &result, a_type, before_blind_instance, tr.blind_instance); }
    let info = step_env_info_fast(st, &result, a_type, need_hand_pot, need_shop_qual);
    if let Some((ii, ff)) = info_out {
        write_info(&info, ii, ff);
    }
    // 時間截斷僅結束取樣，不改變這次真實轉移的 reward state。
    // 對外 info 保持 End；PBRS 等需要階段的獎勵改讀截斷前的 post-action snapshot。
    let reward_info = result.truncation_state.as_deref().map(|snapshot| {
        step_env_info_fast(snapshot, &result, a_type, need_hand_pot, need_shop_qual)
    });
    let mut si = step_info(reward_info.as_ref().unwrap_or(&info));
    // HSM-13：步數上限結束視為時間截斷（不給失敗懲罰），與 env.apply_step_limit_truncation 相同
    let mut truncated = result.truncated;
    if truncated {
        si.game_end = 0;
    }
    let mut r = tr.reward.calculate(&si) as f32;
    tr.ep_ret += r as f64;
    tr.ep_len += 1;

    // 0.10 auto_forced：在無分支強制過渡點自動推進（CASH_OUT 與無法重抽的 Boss SELECT_BLIND），
    // 減少 ~25% 冗餘步數並收緊 γ 折扣視野（預設關閉，維持與既有測試逐位元相同）
    if setup.auto_forced && !result.done {
        for _ in 0..4 {
            let forced_act = if st.open_pack.is_none() && st.stage == Stage::PostBlind {
                Some((ACTION_TYPE_CASH_OUT, 0u32))
            } else if st.open_pack.is_none()
                && st.stage == Stage::PreBlind
                && st.next_blind() == BlindType::Boss
                && !can_reroll_boss(st)
            {
                Some((ACTION_TYPE_SELECT_BLIND, 2u32))
            } else {
                None
            };
            let Some((ft, fid)) = forced_act else { break };
            let before = if event.is_some() { state_key(st) } else { [0; 3] };
            let before_stage = st.stage;
            let before_blind_instance = tr.blind_instance;
            let r2 = execute_step_logic(st, ft, fid, &[]);
            if before_stage != Stage::Blind && st.stage == Stage::Blind { tr.blind_instance += 1; }
            if let Some(ev) = &mut event { ev.record(before, st, &r2, ft, before_blind_instance, tr.blind_instance); }
            let info2 = step_env_info_fast(st, &r2, ft, need_hand_pot, need_shop_qual);
            let reward_info2 = r2.truncation_state.as_deref().map(|snapshot| {
                step_env_info_fast(snapshot, &r2, ft, need_hand_pot, need_shop_qual)
            });
            let mut si2 = step_info(reward_info2.as_ref().unwrap_or(&info2));
            let trunc2 = r2.truncated;
            if trunc2 {
                si2.game_end = 0;
            }
            let rew2 = tr.reward.calculate(&si2) as f32;
            r += rew2;
            tr.ep_ret += rew2 as f64;
            si = si2;
            result = r2;
            truncated = trunc2;
            if result.done {
                break;
            }
        }
    }

    let mut finished = None;
    let mut terminal = None;
    if result.done {
        let mut t = vec![0f32; o.len()];
        let bootstrap_state = result.truncation_state.as_deref().unwrap_or(st);
        if t.len() == COMPACT_OBS_SIZE {
            write_compact_observation(bootstrap_state, &mut t);
        } else {
            t.copy_from_slice(&observation_from_state(bootstrap_state).data);
        }
        terminal = Some(t);
        finished = Some([tr.ep_ret, tr.ep_len as f64, si.ante as f64, (si.game_end == 1) as i64 as f64]);
        *st = setup.new_state(seed);
        let next_sequence = tr.episode_sequence + 1;
        *tr = Track::with_config(tr.reward.config); // 新的一局：保留獎勵設定
        tr.episode_sequence = next_sequence;
    }
    write_obs(st, false, o, m);
    if let (Some(ev), Some(out)) = (event, event_out) { ev.finish(st, tr, out); }
    StepOut { reward: r, done: result.done, truncated, finished, terminal }
}

impl BatchEnv {
    /// step 之後（序列執行）：更新存檔 / PLR 分數，並替剛結束的環境決定新局的起點；換掉起點時重寫該列觀測與遮罩
    fn apply_start_control(&mut self, done_rows: &[(usize, f64)], seeds: &[u64], obs: &mut [f32], mask: &mut [bool]) {
        let w = self.width;
        let n = self.states.len();
        let setup = self.setup;
        let sc = &mut self.start;
        let rng = sc.rng.as_mut().expect("start rng");
        let is_done = {
            let mut d = vec![false; n];
            for &(i, _) in done_rows {
                d[i] = true;
            }
            d
        };
        // 存檔：剛進入某個 Blind（Ante ≥ min_ante）時，以 store_p 的機率存
        if sc.mode == "archive" {
            for i in 0..n {
                let st = &self.states[i];
                let key = (st.ante_num() as i32, st.blind_type.map(|b| b.to_int() as i32).unwrap_or(-1));
                let entered = !is_done[i] && key != sc.last_key[i] && st.stage == joker_env::game::Stage::Blind;
                sc.last_key[i] = key;
                if entered && key.0 >= sc.min_ante && rng.gen::<f64>() < sc.store_p {
                    let max_b = sc.archive.len().saturating_sub(1);
                    let bucket = if sc.by_level { (key.0 as usize).min(max_b) } else { 0 };
                    let arch = &mut sc.archive[bucket];
                    if arch.len() < sc.capacity {
                        arch.push(st.clone());
                    } else {
                        let j = rng.gen_range(0..arch.len());
                        arch[j] = st.clone();
                    }
                }
            }
        }
        for &(i, ret) in done_rows {
            sc.mean_ret = 0.99 * sc.mean_ret + 0.01 * ret;
            let mut replace: Option<EnvState> = None;
            match sc.mode.as_str() {
                "archive" => {
                    let nonempty: Vec<usize> = (0..sc.archive.len()).filter(|&b| !sc.archive[b].is_empty()).collect();
                    if !nonempty.is_empty() && rng.gen::<f64>() < sc.restart_p {
                        // 0.10 AMS 前沿加權抽樣：by_level 時偏向最高 Ante 前沿桶（權重 ∝ (rank+1)^2），把算力集中到最新突破斷崖
                        let b = if sc.by_level && nonempty.len() > 1 {
                            let tot: f64 = (1..=nonempty.len()).map(|r| (r * r) as f64).sum();
                            let mut u = rng.gen::<f64>() * tot;
                            let mut picked = *nonempty.last().unwrap();
                            for (idx, &bk) in nonempty.iter().enumerate() {
                                u -= ((idx + 1) * (idx + 1)) as f64;
                                if u <= 0.0 {
                                    picked = bk;
                                    break;
                                }
                            }
                            picked
                        } else {
                            nonempty[rng.gen_range(0..nonempty.len())]
                        };
                        let mut st = sc.archive[b][rng.gen_range(0..sc.archive[b].len())].clone();
                        st.rng = StdRng::seed_from_u64(rng.gen_range(1..u64::MAX)); // 同一個存檔，之後的隨機事件不同
                        replace = Some(st);
                        sc.restarts += 1;
                    }
                }
                "plr" => {
                    // 剛結束那一局的種子：分數 = |回報 - 平均回報|
                    let s_old = sc.ep_seed[i];
                    if s_old != 0 {
                        let score = (ret - sc.mean_ret).abs();
                        if let Some(e) = sc.plr_seeds.iter_mut().find(|e| e.0 == s_old) {
                            e.1 = score;
                        } else if sc.plr_seeds.len() < sc.plr_cap {
                            sc.plr_seeds.push((s_old, score));
                        } else if let Some((j, _)) = sc.plr_seeds.iter().enumerate().min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)) {
                            if sc.plr_seeds[j].1 < score {
                                sc.plr_seeds[j] = (s_old, score);
                            }
                        }
                    }
                    let mut seed = seeds[i];
                    if !sc.plr_seeds.is_empty() && rng.gen::<f64>() < sc.rho {
                        // 依名次給權重（h(rank) = 1/rank^(1/0.3)），偏向分數高的種子
                        let mut order: Vec<usize> = (0..sc.plr_seeds.len()).collect();
                        order.sort_by(|&a, &b| sc.plr_seeds[b].1.total_cmp(&sc.plr_seeds[a].1));
                        let wts: Vec<f64> = (1..=order.len()).map(|r| (r as f64).powf(-1.0 / 0.3)).collect();
                        let tot: f64 = wts.iter().sum();
                        let mut u = rng.gen::<f64>() * tot;
                        let mut pick = order[0];
                        for (k, &o) in order.iter().enumerate() {
                            u -= wts[k];
                            if u <= 0.0 {
                                pick = o;
                                break;
                            }
                        }
                        seed = sc.plr_seeds[pick].0;
                        replace = Some(setup.new_state(seed));
                    }
                    sc.ep_seed[i] = seed;
                }
                "reuse" => {
                    if sc.reuse_left == 0 {
                        sc.reuse_seed = seeds[i];
                        sc.reuse_left = sc.reuse;
                    }
                    sc.reuse_left -= 1;
                    replace = Some(setup.new_state(sc.reuse_seed));
                }
                _ => {}
            }
            if let Some(st) = replace {
                self.states[i] = st;
                // Archive restarts are new episodes but may begin inside a Blind.
                self.tracks[i].blind_instance = (self.states[i].stage == Stage::Blind) as i64;
                write_obs(&self.states[i], false, &mut obs[i * w..(i + 1) * w], &mut mask[i * MASK..(i + 1) * MASK]);
                if sc.mode == "archive" {
                    sc.last_key[i] = (self.states[i].ante_num() as i32, self.states[i].blind_type.map(|b| b.to_int() as i32).unwrap_or(-1));
                }
            }
        }
    }

    fn next_seed(&mut self) -> u64 {
        match &mut self.rng {
            Some(r) => r.gen_range(1..u64::MAX),
            None => 0, // 0 → OS entropy（與 gRPC 服務相同語義）
        }
    }
}

type Arrays<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
);

fn to_2d<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>, cols: usize) -> PyResult<Bound<'py, PyArray2<T>>> {
    let rows = if cols == 0 { 0 } else { v.len() / cols };
    PyArray1::from_vec(py, v).reshape([rows, cols])
}

#[pymethods]
impl BatchEnv {
    /// BatchEnv(n_envs, seed=None, compact=False, reward_config=None, deck="standard", stake="white", endless=False, smart_tarot=False, auto_forced=False)
    #[new]
    #[pyo3(signature = (n_envs, seed=None, compact=false, reward_config=None, deck="standard", stake="white", endless=false, smart_tarot=false, auto_forced=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(n_envs: usize, seed: Option<u64>, compact: bool, reward_config: Option<&str>, deck: &str, stake: &str, endless: bool, smart_tarot: bool, auto_forced: bool) -> PyResult<Self> {
        let reward_cfg = parse_reward_config(reward_config)?;
        let setup = parse_setup(deck, stake, endless, smart_tarot, auto_forced)?;
        let mut rng = seed.map(StdRng::seed_from_u64);
        let states = (0..n_envs)
            .map(|_| {
                let s = rng.as_mut().map(|r| r.gen_range(1..u64::MAX)).unwrap_or(0);
                setup.new_state(s)
            })
            .collect();
        let width = if compact { COMPACT_OBS_SIZE } else { OBS };
        Ok(Self {
            states,
            tracks: vec![Track::with_config(reward_cfg); n_envs],
            rng,
            width,
            reward_cfg,
            setup,
            start: StartControl { mode: "fresh".into(), ..Default::default() },
        })
    }

    /// 方法篩選：設定新局的起點（見 StartControl）。mode = "fresh" | "archive" | "plr" | "reuse"
    #[pyo3(signature = (mode, store_p=0.05, restart_p=0.5, min_ante=3, capacity=4096, by_level=false, rho=0.5, plr_cap=2048, reuse=2, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn set_start_mode(&mut self, mode: &str, store_p: f64, restart_p: f64, min_ante: i32, capacity: usize, by_level: bool,
                      rho: f64, plr_cap: usize, reuse: u32, seed: u64) -> PyResult<()> {
        if !["fresh", "archive", "plr", "reuse"].contains(&mode) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown start mode {mode:?}")));
        }
        let n = self.states.len();
        self.start = StartControl {
            mode: mode.into(), store_p, restart_p, min_ante, capacity, by_level,
            archive: vec![Vec::new(); 40], last_key: vec![(0, -1); n], rho, plr_cap,
            ep_seed: vec![0; n], reuse: reuse.max(1),
            rng: Some(StdRng::seed_from_u64(seed ^ 0x5eed_5eed)), ..Default::default()
        };
        Ok(())
    }

    /// (存檔數, 從存檔重開的次數, PLR 種子數)
    #[getter]
    fn start_stats(&self) -> (usize, u64, usize) {
        (self.start.archive.iter().map(Vec::len).sum(), self.start.restarts, self.start.plr_seeds.len())
    }

    #[getter]
    fn n_envs(&self) -> usize {
        self.states.len()
    }

    #[getter]
    fn obs_width(&self) -> usize {
        self.width
    }

    /// 重置所有環境；seeds 可逐環境指定（用於與 gRPC 路徑對拍）
    /// 回傳 (obs[n,OBS] f32, mask[n,46] bool, info_i[n,26] i64, info_f[n,9] f32)
    #[pyo3(signature = (seeds=None))]
    fn reset<'py>(&mut self, py: Python<'py>, seeds: Option<Vec<u64>>) -> PyResult<Arrays<'py>> {
        let n = self.states.len();
        let w = self.width;
        let seeds: Vec<u64> = match seeds {
            Some(s) => s,
            None => (0..n).map(|_| self.next_seed()).collect(),
        };
        if seeds.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("seed length mismatch"));
        }
        let mut obs = vec![0f32; n * w];
        let mut mask = vec![false; n * MASK];
        let mut ints = vec![0i64; n * KI];
        let mut floats = vec![0f32; n * KF];
        for tr in &mut self.tracks {
            let next_sequence = tr.episode_sequence + 1;
            *tr = Track::with_config(self.reward_cfg);
            tr.episode_sequence = next_sequence;
        }
        let states = &mut self.states;
        let setup = self.setup;
        py.allow_threads(|| {
            states
                .par_iter_mut()
                .zip(seeds.par_iter())
                .zip(obs.par_chunks_mut(w))
                .zip(mask.par_chunks_mut(MASK))
                .zip(ints.par_chunks_mut(KI).zip(floats.par_chunks_mut(KF)))
                .for_each(|((((st, &seed), o), m), (ii, ff))| {
                    *st = setup.new_state(seed);
                    write_obs(st, false, o, m);
                    write_info(&reset_env_info(st), ii, ff);
                });
        });
        Ok((to_2d(py, obs, w)?, to_2d(py, mask, MASK)?, to_2d(py, ints, KI)?, to_2d(py, floats, KF)?))
    }

    /// 推進所有環境一步（結束的環境自動 reset）。
    /// 回傳 (obs, mask, info_i, info_f, done[n] bool, terminal_obs[k,OBS] f32)
    /// —— info 是「這一步」的資訊（結束時即終局資訊）；obs/mask 對結束的環境已是新局；
    ///    terminal_obs 依序對應 done 為 True 的環境，供時間截斷 bootstrap 使用
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        action_type: PyReadonlyArray1<'py, i64>,
        action_id: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray2<i64>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        let n = self.states.len();
        let w = self.width;
        let at = action_type.as_slice()?.to_vec();
        let aid = action_id.as_slice()?.to_vec();
        if at.len() != n || aid.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {n} actions, got {} / {}",
                at.len(),
                aid.len()
            )));
        }
        let seeds: Vec<u64> = (0..n).map(|_| self.next_seed()).collect();
        let mut obs = vec![0f32; n * w];
        let mut mask = vec![false; n * MASK];
        let mut ints = vec![0i64; n * KI];
        let mut floats = vec![0f32; n * KF];
        let mut done: Vec<Option<Vec<f32>>> = (0..n).map(|_| None).collect();
        let states = &mut self.states;
        let setup = self.setup;
        let tracks = &mut self.tracks;
        py.allow_threads(|| {
            states
                .par_iter_mut()
                .zip(tracks.par_iter_mut())
                .enumerate()
                .zip(obs.par_chunks_mut(w))
                .zip(mask.par_chunks_mut(MASK))
                .zip(ints.par_chunks_mut(KI).zip(floats.par_chunks_mut(KF)))
                .zip(done.par_iter_mut())
                .for_each(|(((((i, (st, tr)), o), m), (ii, ff)), d)| {
                    let out = step_one(st, tr, setup, at[i] as i32, aid[i].max(0) as u32, seeds[i], o, m, Some((ii, ff)), None);
                    *d = out.terminal;
                });
        });
        let k = done.iter().filter(|d| d.is_some()).count();
        let mut term_rows = Vec::with_capacity(k * w);
        for t in done.iter().flatten() {
            term_rows.extend_from_slice(t);
        }
        Ok((
            to_2d(py, obs, w)?,
            to_2d(py, mask, MASK)?,
            to_2d(py, ints, KI)?,
            to_2d(py, floats, KF)?,
            PyArray1::from_vec(py, done.iter().map(|d| d.is_some()).collect::<Vec<bool>>()),
            if k == 0 {
                PyArray1::<f32>::from_vec(py, vec![]).reshape([0, w])?
            } else {
                to_2d(py, term_rows, w)?
            },
        ))
    }

    /// Zero-copy 快速路徑：Rust 直接寫入呼叫端預先配置的陣列（可為 PyTorch pinned memory 的 numpy 視圖），
    /// 不配置任何新的大型陣列。回傳 (terminal_obs[k,W], finished[k,4])（只有結束的環境，通常很少）。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (action_type, action_id, obs_out, mask_out, rew_out, term_out, trunc_out, events_out=None))]
    fn step_fast_into<'py>(
        &mut self,
        py: Python<'py>,
        action_type: PyReadonlyArray1<'py, i64>,
        action_id: PyReadonlyArray1<'py, i64>,
        mut obs_out: PyReadwriteArray2<'py, f32>,
        mut mask_out: PyReadwriteArray2<'py, bool>,
        mut rew_out: PyReadwriteArray1<'py, f32>,
        mut term_out: PyReadwriteArray1<'py, bool>,
        mut trunc_out: PyReadwriteArray1<'py, bool>,
        mut events_out: Option<PyReadwriteArray2<'py, i64>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f64>>)> {
        let n = self.states.len();
        let w = self.width;
        let at = action_type.as_slice()?.to_vec();
        let aid = action_id.as_slice()?.to_vec();
        let obs = obs_out.as_slice_mut()?;
        let mask = mask_out.as_slice_mut()?;
        let rew = rew_out.as_slice_mut()?;
        let term_f = term_out.as_slice_mut()?;
        let trunc_f = trunc_out.as_slice_mut()?;
        if events_out.as_ref().is_some_and(|a| a.shape() != [n, KE]) {
            return Err(pyo3::exceptions::PyValueError::new_err("events_out must have shape [n_envs, len(EVENT_FIELDS)]"));
        }
        let mut events = events_out.as_mut().map(|a| a.as_slice_mut()).transpose()?;
        if at.len() != n || aid.len() != n || obs.len() != n * w || mask.len() != n * MASK || rew.len() != n
            || term_f.len() != n || trunc_f.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err("buffer shape mismatch"));
        }
        let seeds: Vec<u64> = (0..n).map(|_| self.next_seed()).collect();
        let mut term = vec![0f32; 0];
        let mut fin_rows: Vec<(usize, [f64; 4], Vec<f32>)> = Vec::new();
        let states = &mut self.states;
        let setup = self.setup;
        let tracks = &mut self.tracks;
        py.allow_threads(|| {
            let results: Vec<Option<(usize, [f64; 4], Vec<f32>)>> = states
                .par_iter_mut()
                .zip(tracks.par_iter_mut())
                .enumerate()
                .zip(obs.par_chunks_mut(w))
                .zip(mask.par_chunks_mut(MASK))
                .zip(rew.par_iter_mut().zip(term_f.par_iter_mut().zip(trunc_f.par_iter_mut())))
                .zip(event_rows(events.as_deref_mut(), n))
                .map(|(((((i, (st, tr)), o), m), (r, (te, tu))), ev)| {
                    let out = step_one(st, tr, setup, at[i] as i32, aid[i].max(0) as u32, seeds[i], o, m, None, ev);
                    *r = out.reward;
                    *te = out.done && !out.truncated;
                    *tu = out.truncated;
                    match (out.finished, out.terminal) {
                        (Some(f), Some(t)) => Some((i, f, t)),
                        _ => None,
                    }
                })
                .collect();
            fin_rows = results.into_iter().flatten().collect();
        });
        if self.start.mode != "fresh" {
            let done_rows: Vec<(usize, f64)> = fin_rows.iter().map(|(i, f, _)| (*i, f[0])).collect();
            self.apply_start_control(&done_rows, &seeds, obs, mask);
            if let Some(rows) = &mut events {
                for &(i, _) in &done_rows {
                    rows[i * KE + 24..i * KE + 27].copy_from_slice(&state_key(&self.states[i]));
                    rows[i * KE + 32] = self.tracks[i].blind_instance;
                }
            }
        }
        let k = fin_rows.len();
        let mut fin = Vec::with_capacity(k * 4);
        term.reserve(k * w);
        for (_, f, t) in &fin_rows {
            fin.extend_from_slice(f);
            term.extend_from_slice(t);
        }
        Ok((
            if k == 0 { PyArray1::<f32>::from_vec(py, vec![]).reshape([0, w])? } else { to_2d(py, term, w)? },
            if k == 0 { PyArray1::<f64>::from_vec(py, vec![]).reshape([0, 4])? } else { to_2d(py, fin, 4)? },
        ))
    }

    /// 快速路徑：獎勵在 Rust 計算（與 reward.py 逐位元相同），Python 不再逐環境處理。
    /// 回傳 (obs, mask, reward[n] f32, terminated[n] bool, truncated[n] bool,
    ///       terminal_obs[k,OBS] f32（依序對應 done 的環境）, finished[k,4] f64 = (return, length, ante, win))
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (action_type, action_id, events_out=None))]
    fn step_fast<'py>(
        &mut self,
        py: Python<'py>,
        action_type: PyReadonlyArray1<'py, i64>,
        action_id: PyReadonlyArray1<'py, i64>,
        mut events_out: Option<PyReadwriteArray2<'py, i64>>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let n = self.states.len();
        let w = self.width;
        if events_out.as_ref().is_some_and(|a| a.shape() != [n, KE]) {
            return Err(pyo3::exceptions::PyValueError::new_err("events_out must have shape [n_envs, len(EVENT_FIELDS)]"));
        }
        let events = events_out.as_mut().map(|a| a.as_slice_mut()).transpose()?;
        let at = action_type.as_slice()?;
        let aid = action_id.as_slice()?;
        if at.len() != n || aid.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("action length mismatch"));
        }
        let at = at.to_vec();
        let aid = aid.to_vec();
        let seeds: Vec<u64> = (0..n).map(|_| self.next_seed()).collect();
        let mut obs = vec![0f32; n * w];
        let mut mask = vec![false; n * MASK];
        let mut outs: Vec<Option<StepOut>> = (0..n).map(|_| None).collect();
        let states = &mut self.states;
        let setup = self.setup;
        let tracks = &mut self.tracks;
        py.allow_threads(|| {
            states
                .par_iter_mut()
                .zip(tracks.par_iter_mut())
                .enumerate()
                .zip(obs.par_chunks_mut(w))
                .zip(mask.par_chunks_mut(MASK))
                .zip(outs.par_iter_mut())
                .zip(event_rows(events, n))
                .for_each(|(((((i, (st, tr)), o), m), out), ev)| {
                    *out = Some(step_one(st, tr, setup, at[i] as i32, aid[i].max(0) as u32, seeds[i], o, m, None, ev));
                });
        });
        let mut reward = Vec::with_capacity(n);
        let mut terminated = Vec::with_capacity(n);
        let mut truncated = Vec::with_capacity(n);
        let mut term_rows = Vec::new();
        let mut fin = Vec::new();
        for o in outs.into_iter() {
            let o = o.expect("step output");
            reward.push(o.reward);
            terminated.push(o.done && !o.truncated);
            truncated.push(o.truncated);
            if let (Some(t), Some(f)) = (&o.terminal, &o.finished) {
                term_rows.extend_from_slice(t);
                fin.extend_from_slice(f);
            }
        }
        Ok((
            to_2d(py, obs, w)?,
            to_2d(py, mask, MASK)?,
            PyArray1::from_vec(py, reward),
            PyArray1::from_vec(py, terminated),
            PyArray1::from_vec(py, truncated),
            if term_rows.is_empty() { PyArray1::<f32>::from_vec(py, vec![]).reshape([0, w])? } else { to_2d(py, term_rows, w)? },
            if fin.is_empty() { PyArray1::<f64>::from_vec(py, vec![]).reshape([0, 4])? } else { to_2d(py, fin, 4)? },
        ))
    }
}

/// Python 可用的 Rust 獎勵計算器（差分測試用：與 joker_env.reward.RewardCalculator 對拍）
#[pyclass(name = "RewardCalculator")]
#[derive(Default)]
struct PyRewardCalculator {
    inner: RustReward,
}

fn get_i(d: &Bound<'_, PyDict>, k: &str, default: i64) -> PyResult<i64> {
    match d.get_item(k)? {
        Some(v) => {
            if let Ok(b) = v.extract::<bool>() {
                if v.is_instance_of::<pyo3::types::PyBool>() {
                    return Ok(b as i64);
                }
            }
            v.extract::<i64>().or_else(|_| v.extract::<f64>().map(|f| f as i64))
        }
        None => Ok(default),
    }
}

fn get_f(d: &Bound<'_, PyDict>, k: &str, default: f64) -> PyResult<f64> {
    match d.get_item(k)? {
        Some(v) => v.extract::<f64>(),
        None => Ok(default),
    }
}

#[pymethods]
impl PyRewardCalculator {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&str>) -> PyResult<Self> {
        Ok(Self { inner: RustReward::with_config(parse_reward_config(config)?) })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn build_total_hands(&self) -> i64 {
        self.inner.build.total_hands
    }

    /// 與 Python parse_env_info 相同的預設值
    fn calculate(&mut self, d: &Bound<'_, PyDict>) -> PyResult<f64> {
        let si = StepInfo {
            episode_step: get_i(d, "episode_step", 0)?,
            chips: get_i(d, "chips", 0)?,
            blind_target: get_i(d, "blind_target", 0)?,
            ante: get_i(d, "ante", 1)?,
            stage: get_i(d, "stage", 0)?,
            blind_type: get_i(d, "blind_type", -1)?,
            plays_left: get_i(d, "plays_left", 0)?,
            discards_left: get_i(d, "discards_left", 0)?,
            money: get_i(d, "money", 0)?,
            score_delta: get_i(d, "score_delta", 0)?,
            money_delta: get_i(d, "money_delta", 0)?,
            last_action_type: get_i(d, "last_action_type", -1)?,
            last_action_cost: get_i(d, "last_action_cost", 0)?,
            joker_count: get_i(d, "joker_count", 0)?,
            joker_slot_limit: get_i(d, "joker_slot_limit", 5)?,
            game_end: get_i(d, "game_end", 0)?,
            blind_cleared: get_i(d, "blind_cleared", 0)? != 0,
            cards_played: get_i(d, "cards_played", 0)?,
            cards_discarded: get_i(d, "cards_discarded", 0)?,
            hand_type: get_i(d, "hand_type", -1)?,
            tag_id: get_i(d, "tag_id", -1)?,
            consumable_id: get_i(d, "consumable_id", -1)?,
            joker_sold_id: get_i(d, "joker_sold_id", -1)?,
            best_shop_joker_cost: get_i(d, "best_shop_joker_cost", 0)?,
            flush_potential: get_f(d, "flush_potential", 0.0)?,
            straight_potential: get_f(d, "straight_potential", 0.0)?,
            pairs_potential: get_f(d, "pairs_potential", 0.0)?,
            joker_chip_contrib: get_f(d, "joker_chip_contrib", 0.0)?,
            joker_mult_contrib: get_f(d, "joker_mult_contrib", 0.0)?,
            joker_xmult_contrib: get_f(d, "joker_xmult_contrib", 0.0)?,
            score_efficiency: get_f(d, "score_efficiency", 0.0)?,
            boss_blind_id: get_i(d, "boss_blind_id", -1)?,
            shop_quality_score: get_f(d, "shop_quality_score", 0.5)?,
            reroll_count_this_shop: get_i(d, "reroll_count_this_shop", 0)?,
            shop_item_bought: get_i(d, "shop_item_bought", -1)?,
            joker_bought_id: get_i(d, "joker_bought_id", -1)?,
        };
        Ok(self.inner.calculate(&si))
    }
}

#[pymodule]
fn joker_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchEnv>()?;
    m.add_class::<PyRewardCalculator>()?;
    m.add("MAX_STEPS", MAX_STEPS)?;
    m.add("COMPACT_OBS_SIZE", COMPACT_OBS_SIZE)?;
    m.add("OBS_SIZE", OBS)?;
    m.add("ACTION_MASK_SIZE", MASK)?;
    m.add("INT_FIELDS", INT_FIELDS.to_vec())?;
    m.add("ENGINE_VERSION", joker_env::ENGINE_VERSION)?;
    m.add("FLOAT_FIELDS", FLOAT_FIELDS.to_vec())?;
    m.add("EVENT_FIELDS", EVENT_FIELDS.to_vec())?;
    m.add("EVENT_SCHEMA_VERSION", 1)?;
    // 0.3：觀測版面（名稱、"dense" / "id"、寬度、詞彙），Python 端照這張表切片
    let schema: Vec<(&str, &str, usize, &str)> = joker_env::game::obs_schema::SCHEMA
        .iter()
        .map(|f| {
            let k = match f.kind {
                joker_env::game::obs_schema::Kind::Dense => "dense",
                joker_env::game::obs_schema::Kind::Id => "id",
            };
            (f.name, k, f.width, f.vocab)
        })
        .collect();
    m.add("OBS_SCHEMA", schema)?;
    m.add("ACTION_TYPE_COUNT", joker_env::game::ACTION_TYPE_COUNT)?;
    m.add("HAND_SLOTS", joker_env::game::HAND_SIZE)?;
    m.add("JOKER_SLOTS", joker_env::game::JOKER_SLOTS)?;
    m.add("CONSUMABLE_SLOTS", joker_env::game::CONSUMABLE_SLOT_COUNT)?;
    m.add("SHOP_SLOTS", joker_env::game::SHOP_JOKER_COUNT)?;
    m.add("SHOP_VOUCHER_SLOTS", joker_env::game::SHOP_VOUCHER_COUNT)?;
    m.add("SHOP_PACK_SLOTS", joker_env::game::SHOP_PACK_COUNT)?;
    m.add("PACK_SLOTS", joker_env::game::PACK_SLOTS)?;
    Ok(())
}

#[cfg(test)]
mod event_tests;
