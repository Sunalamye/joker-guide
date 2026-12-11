//! Prints which joker ids can appear in the shop (used by scripts/fidelity_audit.py --pool).
use joker_env::game::JokerId;

fn main() {
    let eligible = JokerId::all_shop_eligible();
    let names: Vec<String> = eligible.iter().map(|j| format!("{:?}", j)).collect();
    println!("{}", names.join(","));
}
