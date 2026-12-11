//! name,rarity,implemented,base_cost for every joker id (used by scripts/fidelity_audit.py)
use joker_env::game::joker_def::has_implemented_effect;
use joker_env::game::JokerId;

fn main() {
    for i in 0..joker_env::game::JOKER_COUNT {
        if let Some(j) = JokerId::from_index(i) {
            println!("{:?},{},{},{}", j, j.rarity(), has_implemented_effect(i), j.base_cost());
        }
    }
}
