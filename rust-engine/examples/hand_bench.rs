//! best_hand_type / JokerRules::from_jokers 微基準： cargo run --release --example hand_bench
use std::time::Instant;

use joker_env::game::cards::Card;
use joker_env::game::scoring::best_hand_type;
use joker_env::game::JokerRules;
use rand::{Rng, SeedableRng};

fn main() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let hands: Vec<Vec<Card>> = (0..4096)
        .map(|_| (0..8).map(|_| Card::new(rng.gen_range(1..=13), rng.gen_range(0..4))).collect())
        .collect();
    let rules = JokerRules::default();
    let t = Instant::now();
    let mut acc = 0usize;
    for _ in 0..50 {
        for h in &hands {
            acc += best_hand_type(h, &rules).to_index();
        }
    }
    let per = t.elapsed().as_secs_f64() / (50.0 * hands.len() as f64) * 1e9;
    println!("best_hand_type(8 cards): {per:.0} ns  (checksum {acc})");
}
