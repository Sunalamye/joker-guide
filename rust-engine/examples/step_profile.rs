//! Per-component cost of one env step (release build):
//!   cargo run --release --example step_profile
use std::time::Instant;

use joker_env::game::ACTION_TYPE_COUNT;
use joker_env::service::info::step_env_info;
use joker_env::service::{action_mask_from_state, execute_step_logic, observation_from_state, EnvState};
use rand::{Rng, SeedableRng};

const N_TYPES: usize = ACTION_TYPE_COUNT as usize;

fn main() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let n_envs = 256;
    let mut states: Vec<EnvState> = (0..n_envs).map(|i| EnvState::new(i as u64 + 1)).collect();
    let (mut t_step, mut t_obs, mut t_mask, mut t_info, mut t_reset) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut steps = 0u64;
    let mut per_type = [(0f64, 0u64); N_TYPES];
    let wall = Instant::now();
    for _ in 0..400 {
        for st in states.iter_mut() {
            let m = action_mask_from_state(st, false).data;
            let legal: Vec<usize> = (0..N_TYPES).filter(|&i| m[i] > 0.5).collect();
            let t = legal[rng.gen_range(0..legal.len())] as i32;
            let aid: u32 = if t == 0 { rng.gen_range(1..256) } else { rng.gen_range(0..2) };
            let a = Instant::now();
            let r = execute_step_logic(st, t, aid, &[]);
            let b = Instant::now();
            let o = observation_from_state(st);
            let c = Instant::now();
            let mk = action_mask_from_state(st, r.done);
            let d = Instant::now();
            let inf = step_env_info(st, &r, t);
            let e = Instant::now();
            std::hint::black_box((&o, &mk, &inf));
            if r.done {
                *st = EnvState::new(rng.gen_range(1..u64::MAX));
            }
            let f = Instant::now();
            t_step += (b - a).as_secs_f64();
            per_type[t as usize].0 += (b - a).as_secs_f64();
            per_type[t as usize].1 += 1;
            t_obs += (c - b).as_secs_f64();
            t_mask += (d - c).as_secs_f64();
            t_info += (e - d).as_secs_f64();
            t_reset += (f - e).as_secs_f64();
            steps += 1;
        }
    }
    let us = |x: f64| x / steps as f64 * 1e6;
    println!("steps={steps} wall={:.2}s", wall.elapsed().as_secs_f64());
    println!("per step (single core, µs): step_logic {:.2} | observation {:.2} | mask {:.2} | info {:.2} | reset {:.2} | total {:.2}",
        us(t_step), us(t_obs), us(t_mask), us(t_info), us(t_reset), us(t_step + t_obs + t_mask + t_info + t_reset));
    let names = [
        "SELECT", "PLAY", "DISCARD", "SELECT_BLIND", "CASH_OUT", "BUY_SHOP", "NEXT_ROUND", "REROLL", "SELL", "SKIP", "USE",
        "VOUCHER", "PACK", "PICK_PACK", "SKIP_PACK", "REROLL_BOSS", "SELL_CONS",
    ];
    for (i, (t, n)) in per_type.iter().enumerate() {
        if *n > 0 { println!("  {:13} n={:6} avg {:7.2} µs  share {:5.1}%", names[i], n, t / *n as f64 * 1e6, t / t_step * 100.0); }
    }
}
