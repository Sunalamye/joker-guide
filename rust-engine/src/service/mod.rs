//! 服務層模組
#![allow(dead_code)]
#![allow(unused_imports)]

pub mod action_mask;
pub mod info;
pub mod observation;
pub mod play_best;
pub mod scoring;
pub mod pipeline;
pub mod joker_events;
pub mod state;
pub mod step;
pub mod tag_events;

pub use action_mask::action_mask_from_state;
pub use observation::observation_from_state;
pub use scoring::{
    build_held_hand, build_selected_hand, calculate_play_score, calculate_play_score_with_held,
    CardScoreResult,
};
pub use state::{ConsumableKind, EnvState};
pub use step::{
    apply_boss_blind_start_effects, calculate_hand_potential, evaluate_active_hand_type,
    execute_step_logic, execute_use_consumable, purge_destroyed_jokers, StepResult,
};

#[cfg(test)]
mod integration_tests;
#[cfg(test)]
mod audit_ab_tests;
#[cfg(test)]
mod audit_l_tests;
#[cfg(test)]
mod audit_f_tests;
#[cfg(test)]
mod audit_g_tests;
#[cfg(test)]
mod audit_h_tests;
#[cfg(test)]
mod audit_i_tests;
#[cfg(test)]
mod audit_k_tests;
#[cfg(test)]
mod audit_m_tests;
#[cfg(test)]
mod audit_n_tests;
#[cfg(test)]
mod audit_o_tests;
#[cfg(test)]
mod v06_tests;
#[cfg(test)]
mod v09_tests;
#[cfg(test)]
mod v010_tests;
#[cfg(test)]
mod observation_spec_tests;
#[cfg(test)]
mod reward_golden_tests;
#[cfg(test)]
pub(crate) mod state_machine_audit;
#[cfg(test)]
pub(crate) mod invariant_tests;
#[cfg(test)]
mod regression_props;

#[cfg(test)]
mod v011_tests;
