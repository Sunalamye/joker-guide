//! joker_core：Joker Guide 遊戲引擎的 PyO3 同行程批次介面
//!
//! 取代 gRPC + 逐環境 Python 迴圈：一次呼叫推進 N 個環境（rayon 平行、釋放 GIL），
//! 觀測 / mask / info 直接寫進 numpy 陣列。遊戲邏輯與 EnvInfo 組裝和 gRPC 服務共用同一份程式碼
//! （joker_env::service::{execute_step_logic, info::step_env_info}）。

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use joker_env::game::{ACTION_MASK_SIZE, OBS_SIZE};
use joker_env::proto::EnvInfo;
use joker_env::service::info::{reset_env_info, step_env_info};
use joker_env::service::{action_mask_from_state, execute_step_logic, observation_from_state, EnvState};

const OBS: usize = OBS_SIZE as usize;
const MASK: usize = ACTION_MASK_SIZE as usize;

/// EnvInfo 整數欄位（順序即 info_i 的欄位順序；blind_cleared 以 0/1 表示）
const INT_FIELDS: [&str; 26] = [
    "episode_step", "chips", "mult", "blind_target", "ante", "stage", "blind_type", "plays_left",
    "discards_left", "money", "score_delta", "money_delta", "last_action_type", "last_action_cost",
    "joker_count", "joker_slot_limit", "game_end", "blind_cleared", "cards_played", "cards_discarded",
    "hand_type", "tag_id", "consumable_id", "joker_sold_id", "best_shop_joker_cost", "boss_blind_id",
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
    ];
    ints.copy_from_slice(&v);
    let f: [f32; KF] = [
        i.flush_potential, i.straight_potential, i.pairs_potential, i.joker_chip_contrib,
        i.joker_mult_contrib, i.joker_xmult_contrib, i.score_efficiency, i.shop_quality_score,
        i.reroll_count_this_shop as f32,
    ];
    floats.copy_from_slice(&f);
}

fn write_obs(state: &EnvState, done: bool, obs: &mut [f32], mask: &mut [bool]) {
    obs.copy_from_slice(&observation_from_state(state).data);
    for (m, v) in mask.iter_mut().zip(action_mask_from_state(state, done).data) {
        *m = v > 0.5;
    }
}

#[pyclass]
struct BatchEnv {
    states: Vec<EnvState>,
    rng: Option<StdRng>,
}

impl BatchEnv {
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
    /// BatchEnv(n_envs, seed=None)：seed=None 時每局用 OS entropy
    #[new]
    #[pyo3(signature = (n_envs, seed=None))]
    fn new(n_envs: usize, seed: Option<u64>) -> Self {
        let mut rng = seed.map(StdRng::seed_from_u64);
        let states = (0..n_envs)
            .map(|_| {
                let s = rng.as_mut().map(|r| r.gen_range(1..u64::MAX)).unwrap_or(0);
                EnvState::new(s)
            })
            .collect();
        Self { states, rng }
    }

    #[getter]
    fn n_envs(&self) -> usize {
        self.states.len()
    }

    /// 重置所有環境；seeds 可逐環境指定（用於與 gRPC 路徑對拍）
    /// 回傳 (obs[n,OBS] f32, mask[n,46] bool, info_i[n,26] i64, info_f[n,9] f32)
    #[pyo3(signature = (seeds=None))]
    fn reset<'py>(&mut self, py: Python<'py>, seeds: Option<Vec<u64>>) -> PyResult<Arrays<'py>> {
        let n = self.states.len();
        let seeds: Vec<u64> = match seeds {
            Some(s) => s,
            None => (0..n).map(|_| self.next_seed()).collect(),
        };
        let mut obs = vec![0f32; n * OBS];
        let mut mask = vec![false; n * MASK];
        let mut ints = vec![0i64; n * KI];
        let mut floats = vec![0f32; n * KF];
        let states = &mut self.states;
        py.allow_threads(|| {
            states
                .par_iter_mut()
                .zip(seeds.par_iter())
                .zip(obs.par_chunks_mut(OBS))
                .zip(mask.par_chunks_mut(MASK))
                .zip(ints.par_chunks_mut(KI).zip(floats.par_chunks_mut(KF)))
                .for_each(|((((st, &seed), o), m), (ii, ff))| {
                    *st = EnvState::new(seed);
                    write_obs(st, false, o, m);
                    write_info(&reset_env_info(st), ii, ff);
                });
        });
        Ok((to_2d(py, obs, OBS)?, to_2d(py, mask, MASK)?, to_2d(py, ints, KI)?, to_2d(py, floats, KF)?))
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
        let mut obs = vec![0f32; n * OBS];
        let mut term = vec![0f32; n * OBS];
        let mut mask = vec![false; n * MASK];
        let mut ints = vec![0i64; n * KI];
        let mut floats = vec![0f32; n * KF];
        let mut done = vec![false; n];
        let states = &mut self.states;
        py.allow_threads(|| {
            states
                .par_iter_mut()
                .enumerate()
                .zip(obs.par_chunks_mut(OBS).zip(term.par_chunks_mut(OBS)))
                .zip(mask.par_chunks_mut(MASK))
                .zip(ints.par_chunks_mut(KI).zip(floats.par_chunks_mut(KF)))
                .zip(done.par_iter_mut())
                .for_each(|(((((i, st), (o, t)), m), (ii, ff)), d)| {
                    let a_type = at[i] as i32;
                    let result = execute_step_logic(st, a_type, aid[i].max(0) as u32, &[]);
                    write_info(&step_env_info(st, &result, a_type), ii, ff);
                    if result.done {
                        *d = true;
                        t.copy_from_slice(&observation_from_state(st).data);
                        *st = EnvState::new(seeds[i]);
                    }
                    write_obs(st, false, o, m);
                });
        });
        let k = done.iter().filter(|&&d| d).count();
        let mut term_rows = Vec::with_capacity(k * OBS);
        for (i, &d) in done.iter().enumerate() {
            if d {
                term_rows.extend_from_slice(&term[i * OBS..(i + 1) * OBS]);
            }
        }
        Ok((
            to_2d(py, obs, OBS)?,
            to_2d(py, mask, MASK)?,
            to_2d(py, ints, KI)?,
            to_2d(py, floats, KF)?,
            PyArray1::from_vec(py, done),
            if k == 0 {
                PyArray1::<f32>::from_vec(py, vec![]).reshape([0, OBS])?
            } else {
                to_2d(py, term_rows, OBS)?
            },
        ))
    }
}

#[pymodule]
fn joker_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchEnv>()?;
    m.add("OBS_SIZE", OBS)?;
    m.add("ACTION_MASK_SIZE", MASK)?;
    m.add("INT_FIELDS", INT_FIELDS.to_vec())?;
    m.add("FLOAT_FIELDS", FLOAT_FIELDS.to_vec())?;
    Ok(())
}
