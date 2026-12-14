use super::*;
use joker_env::game::{
    Ante, BossBlind, ACTION_TYPE_NEXT_ROUND, ACTION_TYPE_PLAY, ACTION_TYPE_PLAY_BEST,
    ACTION_TYPE_SELECT, ACTION_TYPE_SKIP_BLIND,
};

fn setup(auto_forced: bool) -> Setup {
    parse_setup("red", "white", false, false, auto_forced).unwrap()
}

fn run(
    st: &mut EnvState,
    tr: &mut Track,
    setup: Setup,
    action: i32,
    events: Option<&mut [i64]>,
) -> (StepOut, Vec<f32>, Vec<bool>) {
    let mut obs = vec![0.0; COMPACT_OBS_SIZE];
    let mut mask = vec![false; MASK];
    let result = step_one(
        st, tr, setup, action, 0, 197, &mut obs, &mut mask, None, events,
    );
    (result, obs, mask)
}

#[test]
fn events_do_not_change_trajectory_or_rng() {
    for forced in [false, true] {
        let setup = setup(forced);
        let mut st = setup.new_state(9);
        let mut other = st.clone();
        let mut track = Track::with_config(RewardConfig::default());
        let mut other_track = track.clone();
        let mut mask = vec![false; MASK];
        let mut completed = 0;
        for _ in 0..500 {
            write_action_mask_bool(&st, false, &mut mask);
            let action = if mask[ACTION_TYPE_PLAY_BEST as usize] {
                ACTION_TYPE_PLAY_BEST
            } else if mask[ACTION_TYPE_SELECT_BLIND as usize] {
                ACTION_TYPE_SELECT_BLIND
            } else if mask[ACTION_TYPE_CASH_OUT as usize] {
                ACTION_TYPE_CASH_OUT
            } else if mask[ACTION_TYPE_NEXT_ROUND as usize] {
                ACTION_TYPE_NEXT_ROUND
            } else {
                (1..19).find(|&i| mask[i]).unwrap_or(0) as i32
            };
            let mut events = [0; KE];
            let (a, ao, am) = run(&mut st, &mut track, setup, action, None);
            let (b, bo, bm) = run(
                &mut other,
                &mut other_track,
                setup,
                action,
                Some(&mut events),
            );
            assert_eq!(ao, bo);
            assert_eq!(am, bm);
            assert_eq!(a.reward, b.reward);
            assert_eq!(a.done, b.done);
            assert_eq!(a.truncated, b.truncated);
            assert_eq!(a.finished, b.finished);
            assert_eq!(a.terminal, b.terminal);
            if a.done {
                completed += 1;
                assert_eq!(events[32], 0);
            }
            assert_eq!(st.rng.clone().gen::<u64>(), other.rng.clone().gen::<u64>());
        }
        assert!(completed > 0);
    }
}

#[test]
fn clear_is_preserved_across_forced_cash_out() {
    let setup = setup(true);
    let mut st = setup.new_state(9);
    execute_step_logic(&mut st, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    st.score = 1_000_000.0;
    let mut tr = Track::with_config(RewardConfig::default());
    tr.blind_instance = 1;
    let mut e = [0; KE];
    run(&mut st, &mut tr, setup, ACTION_TYPE_PLAY_BEST, Some(&mut e));
    assert_eq!(e[5], 1); // pre-state is battle
    assert_eq!(e[14], 1); // clear survived CASH_OUT's separate StepResult
    assert_eq!(e[33], 1);
    assert_eq!(&e[20..22], &[1, 0]); // Ante 1 Small
    assert_eq!(e[19], 2);
    assert_eq!(e[8], 3); // post-state is shop
    assert_eq!(e[12], 1);
    assert!(e[11] > 0);
}

#[test]
fn zero_score_is_a_valid_play_and_skip_is_not_clear() {
    let setup = setup(false);
    let mut st = setup.new_state(9);
    execute_step_logic(&mut st, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    st.boss_blind = Some(BossBlind::ThePsychic);
    st.blind_type = Some(BlindType::Boss);
    st.selected_mask = 1;
    let mut tr = Track::with_config(RewardConfig::default());
    let mut e = [0; KE];
    run(&mut st, &mut tr, setup, ACTION_TYPE_PLAY, Some(&mut e));
    assert_eq!(e[11], 0);
    assert_eq!(e[12], 1);
    assert_eq!(e[13], 1);
    st = setup.new_state(9);
    run(
        &mut st,
        &mut tr,
        setup,
        ACTION_TYPE_SKIP_BLIND,
        Some(&mut e),
    );
    assert_eq!(e[15], 1);
    assert_eq!(e[14], 0);
    assert_eq!(&e[22..24], &[1, 0]);
    assert_eq!(e[12], 0);
}

#[test]
fn terminal_event_is_before_autoreset_and_has_explicit_reason() {
    let setup = setup(false);
    let mut st = setup.new_state(9);
    st.episode_step = MAX_STEPS - 1;
    let mut tr = Track::with_config(RewardConfig::default());
    tr.episode_sequence = 7;
    let mut e = [0; KE];
    let (out, _, _) = run(&mut st, &mut tr, setup, ACTION_TYPE_SELECT, Some(&mut e));
    assert!(out.truncated);
    let mut expected_bootstrap = setup.new_state(9);
    expected_bootstrap.episode_step = MAX_STEPS;
    let mut expected_obs = vec![0.0; COMPACT_OBS_SIZE];
    write_compact_observation(&expected_bootstrap, &mut expected_obs);
    assert_eq!(out.terminal.as_ref().unwrap(), &expected_obs);
    assert_eq!(&e[16..19], &[0, 1, 0]);
    assert_eq!(&e[..2], &[7, 8]);
    assert_eq!(e[8], 4); // terminal
    assert_eq!(e[26], 0); // reset observation
    assert_eq!(e[28], MAX_STEPS as i64);
    assert_eq!(e[32], 0);
    assert_eq!(st.episode_step, 0);

    st.stage = Stage::Shop;
    st.blind_type = Some(BlindType::Boss);
    st.ante = Ante::Eight;
    run(
        &mut st,
        &mut tr,
        setup,
        ACTION_TYPE_NEXT_ROUND,
        Some(&mut e),
    );
    assert_eq!(&e[16..19], &[1, 0, 1]);
    assert_eq!(e[6], 8);
    assert_eq!(e[24], 1);
    assert_eq!(&e[..2], &[8, 9]);

    execute_step_logic(&mut st, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    st.hand.clear();
    st.deck.clear();
    st.consumables.clear();
    st.episode_step = MAX_STEPS - 1;
    let (out, _, _) = run(&mut st, &mut tr, setup, ACTION_TYPE_SELECT, Some(&mut e));
    assert!(out.done && !out.truncated);
    assert_eq!(&e[16..19], &[1, 0, 0]);
    assert_eq!(&e[..2], &[9, 10]);
}

#[test]
fn repeated_ante_blind_has_a_new_instance() {
    let setup = setup(false);
    let mut st = setup.new_state(9);
    let mut tr = Track::with_config(RewardConfig::default());
    let mut e = [0; KE];
    run(
        &mut st,
        &mut tr,
        setup,
        ACTION_TYPE_SELECT_BLIND,
        Some(&mut e),
    );
    assert_eq!(e[31], 1);
    // Hieroglyph/Petroglyph can revisit an Ante; the display key is not an identity.
    st.stage = Stage::PreBlind;
    st.blind_type = None;
    st.ante = Ante::One;
    run(
        &mut st,
        &mut tr,
        setup,
        ACTION_TYPE_SELECT_BLIND,
        Some(&mut e),
    );
    assert_eq!(e[31], 2);
    assert_eq!(e[6], 1);
    assert_eq!(e[7], 0);
}

#[test]
fn forced_boss_entry_gets_a_unique_instance() {
    let setup = setup(true);
    let mut st = setup.new_state(9);
    st.blind_type = Some(BlindType::Small);
    let mut tr = Track::with_config(RewardConfig::default());
    tr.blind_instance = 3;
    let mut e = [0; KE];
    run(
        &mut st,
        &mut tr,
        setup,
        ACTION_TYPE_SKIP_BLIND,
        Some(&mut e),
    );
    assert_eq!(e[15], 1);
    assert_eq!(&e[22..24], &[1, 1]);
    assert_eq!(e[19], 2);
    assert_eq!(e[30], 3);
    assert_eq!(e[31], 4);
    assert_eq!(e[8], 1);
}

#[test]
fn clear_at_time_limit_retains_both_events() {
    let setup = setup(true);
    for remaining in [1, 2] {
        let mut st = setup.new_state(9);
        execute_step_logic(&mut st, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        st.score = 1_000_000.0;
        st.episode_step = MAX_STEPS - remaining;
        let mut tr = Track::with_config(RewardConfig::default());
        tr.blind_instance = 1;
        let mut e = [0; KE];
        let (out, _, _) = run(&mut st, &mut tr, setup, ACTION_TYPE_PLAY_BEST, Some(&mut e));
        assert!(out.truncated);
        assert_eq!(e[14], 1);
        assert_eq!(e[17], 1);
        assert_eq!(e[33], 1);
        assert_eq!(e[19], remaining as i64); // cap on PLAY or forced CASH_OUT
    }
}

#[test]
fn pbrs_time_limit_reward_uses_the_live_post_action_state() {
    let cfg = RewardConfig::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/reward/pbrs.json"
    )))
    .unwrap();
    for forced in [false, true] {
        let setup = setup(forced);
        let mut live = setup.new_state(7);
        let mut capped = setup.new_state(7);
        let mut live_track = Track::with_config(cfg);
        let mut cap_track = Track::with_config(cfg);
        for (state, track) in [(&mut live, &mut live_track), (&mut capped, &mut cap_track)] {
            run(state, track, setup, ACTION_TYPE_SELECT_BLIND, None);
            for _ in 0..MAX_STEPS - 3 {
                run(state, track, setup, ACTION_TYPE_SELECT, None);
            }
        }
        let (normal, live_obs, _) = run(
            &mut live,
            &mut live_track,
            setup,
            ACTION_TYPE_PLAY_BEST,
            None,
        );
        run(&mut capped, &mut cap_track, setup, ACTION_TYPE_SELECT, None);
        let mut obs = vec![0.0; COMPACT_OBS_SIZE];
        let mut mask = vec![false; MASK];
        let mut ints = [0; KI];
        let mut floats = [0.0; KF];
        let mut events = [0; KE];
        let limited = step_one(
            &mut capped,
            &mut cap_track,
            setup,
            ACTION_TYPE_PLAY_BEST,
            0,
            197,
            &mut obs,
            &mut mask,
            Some((&mut ints, &mut floats)),
            Some(&mut events),
        );
        assert!(!normal.done);
        assert!(limited.done && limited.truncated);
        assert!(normal.reward > 0.0);
        assert_eq!(limited.reward, normal.reward);
        assert_eq!(events[11], 108); // Same real hand, one policy step apart.
        assert_eq!(events[14], 0); // This hand did not clear the Blind.
        assert_eq!(events[8], 4); // External post-state remains End.
        assert_eq!(
            ints[INT_FIELDS.iter().position(|name| *name == "stage").unwrap()],
            4
        );
        assert_eq!(
            ints[INT_FIELDS
                .iter()
                .position(|name| *name == "game_end")
                .unwrap()],
            2
        );
        let mut expected_bootstrap = live_obs;
        expected_bootstrap[11] = 1.0; // Only elapsed-step observation differs.
        assert_eq!(limited.terminal.as_ref().unwrap(), &expected_bootstrap);
    }
}
