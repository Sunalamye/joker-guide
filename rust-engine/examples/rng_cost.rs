//! RNG 成本：StdRng(ChaCha12) 單次 gen 的耗時，用於估計換 RNG 的上限收益
use rand::{Rng, SeedableRng};
use std::time::Instant;
fn main() {
    let mut r = rand::rngs::StdRng::seed_from_u64(1);
    let n = 50_000_000u64;
    let t = Instant::now();
    let mut acc = 0u64;
    for _ in 0..n { acc = acc.wrapping_add(r.gen::<u64>()); }
    let std_ns = t.elapsed().as_nanos() as f64 / n as f64;
    let mut s = rand::rngs::SmallRng::seed_from_u64(1);
    let t = Instant::now();
    for _ in 0..n { acc = acc.wrapping_add(s.gen::<u64>()); }
    let small_ns = t.elapsed().as_nanos() as f64 / n as f64;
    println!("StdRng {std_ns:.2} ns/u64, SmallRng {small_ns:.2} ns/u64 ({acc})");
}
