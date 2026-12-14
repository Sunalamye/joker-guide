use super::state::EnvState;
use super::step::execute_step_logic;
use crate::game::{
    Ante, BlindType, GameEnd, Stage, ACTION_TYPE_NEXT_ROUND, ACTION_TYPE_SELECT,
    ACTION_TYPE_SELECT_BLIND, MAX_STEPS,
};

fn into_blind(state: &mut EnvState) {
    state.stage = Stage::PreBlind;
    execute_step_logic(state, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(state.stage, Stage::Blind);
}

#[test]
fn v011_explicit_step_limit_reason_respects_endless_budget() {
    for endless in [false, true] {
        let mut state = EnvState::new(19);
        state.endless_mode = endless;
        let cap = if endless { MAX_STEPS * 4 } else { MAX_STEPS };
        state.episode_step = cap - 1;
        let r = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0, &[]);
        assert!(r.done && r.truncated);
        assert_eq!(r.truncation_state.as_ref().unwrap().stage, Stage::PreBlind);
        assert_eq!(state.episode_step, cap);
    }
    let mut state = EnvState::new(19);
    state.endless_mode = true;
    state.episode_step = MAX_STEPS - 1;
    let r = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0, &[]);
    assert!(!r.done && !r.truncated);
    assert!(r.truncation_state.is_none());
}

#[test]
fn v011_natural_loss_at_step_limit_is_not_time_truncation() {
    for endless in [false, true] {
        let mut state = EnvState::new(19);
        state.endless_mode = endless;
        into_blind(&mut state);
        state.episode_step = if endless {
            MAX_STEPS * 4 - 1
        } else {
            MAX_STEPS - 1
        };
        state.hand.clear();
        state.deck.clear();
        state.consumables.clear();
        let r = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0, &[]);
        assert!(r.done);
        assert!(!r.truncated);
        assert_eq!(state.stage, Stage::End(GameEnd::Lose));
    }
}

#[test]
fn v011_natural_win_at_step_limit_is_not_time_truncation() {
    let mut state = EnvState::new(19);
    state.stage = Stage::Shop;
    state.blind_type = Some(BlindType::Boss);
    state.ante = Ante::Eight;
    state.episode_step = MAX_STEPS - 1;
    let r = execute_step_logic(&mut state, ACTION_TYPE_NEXT_ROUND, 0, &[]);
    assert!(r.done);
    assert!(!r.truncated);
    assert_eq!(state.stage, Stage::End(GameEnd::Win));
}
