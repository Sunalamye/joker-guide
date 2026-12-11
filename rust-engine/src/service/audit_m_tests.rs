//! 稽核 M：機率。遊戲的機率都是「G.GAME.probabilities.normal / n」，Oops! All 6s 每張讓 normal ×2。
//! 計分時的機率（Lucky、Glass、8 Ball、Business Card、Space Joker、Bloodstone）由 golden 測試對拍（含 Oops）。

use crate::game::{DeckType, JokerId, JokerSlot, Stake};
use crate::service::joker_events::{booster_opened, end_of_round};
use crate::service::EnvState;

fn with(jokers: &[JokerId], roll: f64) -> EnvState {
    let mut s = EnvState::new_with_config(31, DeckType::Red, Stake::White);
    s.jokers = jokers.iter().map(|&j| JokerSlot::new(j)).collect();
    s.consumables.items.clear();
    s.fixed_roll = Some(roll);
    s
}

#[test]
fn m_round_end_and_pack_odds_double_with_oops() {
    // Gros Michel：1/6 滅絕
    let gone = |jokers: &[JokerId], roll: f64| {
        let mut s = with(jokers, roll);
        end_of_round(&mut s, false);
        !s.jokers.iter().any(|j| j.enabled && j.id == JokerId::Gros_Michel)
    };
    assert!(gone(&[JokerId::Gros_Michel], 0.15));
    assert!(!gone(&[JokerId::Gros_Michel], 0.2));
    assert!(gone(&[JokerId::Gros_Michel, JokerId::OopsAll6s], 0.3));
    assert!(!gone(&[JokerId::Gros_Michel, JokerId::OopsAll6s], 0.34));
    // Cavendish：1/1000
    let gone = |jokers: &[JokerId], roll: f64| {
        let mut s = with(jokers, roll);
        end_of_round(&mut s, false);
        !s.jokers.iter().any(|j| j.enabled && j.id == JokerId::Cavendish)
    };
    assert!(gone(&[JokerId::Cavendish], 0.0009));
    assert!(!gone(&[JokerId::Cavendish], 0.0011));
    assert!(gone(&[JokerId::Cavendish, JokerId::OopsAll6s, JokerId::OopsAll6s], 0.0039));
    // Hallucination：開包 1/2 給 Tarot
    let tarot = |jokers: &[JokerId], roll: f64| {
        let mut s = with(jokers, roll);
        booster_opened(&mut s);
        !s.consumables.items.is_empty()
    };
    assert!(tarot(&[JokerId::Hallucination], 0.4));
    assert!(!tarot(&[JokerId::Hallucination], 0.6));
    assert!(tarot(&[JokerId::Hallucination, JokerId::OopsAll6s], 0.9));
    // 被 debuff 的 Oops! 不加倍
    let mut s = with(&[JokerId::OopsAll6s, JokerId::OopsAll6s], 0.0);
    assert_eq!(s.probability_normal(), 4.0);
    s.jokers[0].debuffed = true;
    assert_eq!(s.probability_normal(), 2.0);
}
