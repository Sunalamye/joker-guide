use super::Track;
use joker_env::game::{GameEnd, Stage, ACTION_TYPE_SKIP_BLIND};
use joker_env::service::EnvState;
use rayon::iter::Either;
use rayon::prelude::*;

/// Optional training telemetry: one int64 row per policy decision, never policy inputs.
/// post_* is before autoreset; next_* identifies the state returned in obs.
pub(super) const EVENT_FIELDS: [&str; 34] = [
    "episode_sequence",
    "next_episode_sequence",
    "decision_index",
    "pre_ante",
    "pre_blind_type",
    "pre_stage",
    "post_ante",
    "post_blind_type",
    "post_stage",
    "action_type",
    "action_id",
    "score_delta",
    "score_valid",
    "play_count",
    "blind_cleared",
    "blind_skipped",
    "terminated",
    "truncated",
    "win",
    "native_transitions",
    "cleared_ante",
    "cleared_blind_type",
    "skipped_ante",
    "skipped_blind_type",
    "next_ante",
    "next_blind_type",
    "next_stage",
    "pre_episode_step",
    "post_episode_step",
    "score_saturated",
    "pre_blind_instance",
    "post_blind_instance",
    "next_blind_instance",
    "cleared_blind_instance",
];
pub(super) const KE: usize = EVENT_FIELDS.len();

pub(super) fn state_key(st: &EnvState) -> [i64; 3] {
    let stage = match st.stage {
        Stage::PreBlind => 0,
        Stage::Blind => 1,
        Stage::PostBlind => 2,
        Stage::Shop => 3,
        Stage::End(_) => 4,
    };
    let blind = if st.stage == Stage::PreBlind {
        st.next_blind().to_int() as i64
    } else {
        st.blind_type.map(|b| b.to_int() as i64).unwrap_or(-1)
    };
    [st.ante_num() as i64, blind, stage]
}

pub(super) fn event_rows(
    events: Option<&mut [i64]>,
    n: usize,
) -> impl IndexedParallelIterator<Item = Option<&mut [i64]>> {
    match events {
        Some(rows) => Either::Left(rows.par_chunks_mut(KE).map(Some)),
        None => Either::Right((0..n).into_par_iter().map(|_| None)),
    }
}

pub(super) struct DecisionEvent([i64; KE]);

impl DecisionEvent {
    pub(super) fn before(st: &EnvState, tr: &Track, a_type: i32, a_id: u32) -> Self {
        let mut row = [0; KE];
        row[0] = tr.episode_sequence;
        row[2] = tr.ep_len;
        row[3..6].copy_from_slice(&state_key(st));
        row[9] = a_type as i64;
        row[10] = a_id as i64;
        row[20..24].fill(-1);
        row[27] = st.episode_step as i64;
        row[30] = tr.blind_instance;
        row[33] = -1;
        Self(row)
    }

    pub(super) fn record(
        &mut self,
        before: [i64; 3],
        st: &EnvState,
        result: &joker_env::service::StepResult,
        action: i32,
        pre_blind_instance: i64,
        post_blind_instance: i64,
    ) {
        self.0[19] += 1;
        if result.cards_played > 0 {
            // A valid zero-scoring hand is still supervised. Engine scores are i64-saturated.
            self.0[11] = self.0[11].saturating_add(result.score_delta);
            self.0[12] = 1;
            self.0[13] += 1;
            if result.score_delta == i64::MAX
                || result.score_delta == i64::MIN
                || self.0[11] == i64::MAX
                || self.0[11] == i64::MIN
            {
                self.0[29] = 1;
            }
        }
        if result.blind_cleared {
            self.0[14] += 1;
            self.0[20..22].copy_from_slice(&before[..2]);
            self.0[33] = pre_blind_instance;
        }
        if action == ACTION_TYPE_SKIP_BLIND && before[2] == 0 && state_key(st)[..2] != before[..2] {
            self.0[15] += 1;
            self.0[22..24].copy_from_slice(&before[..2]);
        }
        self.0[6..9].copy_from_slice(&state_key(st));
        self.0[16] = (result.done && !result.truncated) as i64;
        self.0[17] = result.truncated as i64;
        self.0[18] = matches!(st.stage, Stage::End(GameEnd::Win)) as i64;
        self.0[28] = st.episode_step as i64;
        self.0[31] = post_blind_instance;
    }

    pub(super) fn finish(mut self, st: &EnvState, tr: &Track, out: &mut [i64]) {
        self.0[1] = tr.episode_sequence;
        self.0[24..27].copy_from_slice(&state_key(st));
        self.0[32] = tr.blind_instance;
        out.copy_from_slice(&self.0);
    }
}
