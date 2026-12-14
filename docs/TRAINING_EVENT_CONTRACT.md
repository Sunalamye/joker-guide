# Training events (Engine 0.11)

`joker_core.EVENT_SCHEMA_VERSION == 1` defines optional telemetry for the native
training paths. It does not add policy observation features or consume randomness.

```python
events = np.empty((env.n_envs, len(joker_core.EVENT_FIELDS)), dtype=np.int64)
result = env.step_fast(action_type, action_id, events_out=events)
# The zero-copy path accepts the same optional final keyword.
columns = {name: events[:, i] for i, name in enumerate(joker_core.EVENT_FIELDS)}
```

The buffer must be writable, contiguous, and have exactly the stated shape. Both
`step_fast` and `step_fast_into` preserve their old return tuples. Omitting the
buffer skips telemetry construction and writes; it does not change RNG, rewards,
actions, observations, or reset seeds. The array is overwritten on every call;
callers retaining labels must copy the needed values before another step.

## Identity and state timing

- A full key is `(run_namespace, global_env_slot, episode_sequence)`; the caller
  supplies a new namespace when constructing environments or restarting a run.
  Native sequence numbers start at zero and increment on explicit and automatic
  reset. Duplicate seeds do not imply duplicate episodes.
- `pre_blind_instance` is a per-episode counter that increments every time a Blind
  is entered. Zero means no Blind has yet been entered. A unique battle key is
  `(episode_key, pre_blind_instance)`, only for `pre_stage == 1`. Do not use
  `(ante, blind_type)` as an identity: Hieroglyph/Petroglyph can repeat that pair.
- `decision_index` is the zero-based policy decision index of the original action.
- `pre_*` describes the state used for that decision. `post_*` describes the final
  native state before autoreset. `next_*` describes the returned observation,
  including a start-mode replacement when applicable.
- Stages are 0 PreBlind, 1 Blind, 2 PostBlind, 3 Shop, 4 End. Open packs are
  represented in the observation, not as another stage integer. In PreBlind,
  `*_blind_type` denotes the next offered Blind; otherwise it denotes the current
  or just-completed Blind. Ante/type are descriptive fields, not unique keys.

## Event fields

The authoritative ordering is `joker_core.EVENT_FIELDS` (34 int64 columns):

| Group | Fields |
|---|---|
| Episode | `episode_sequence`, `next_episode_sequence`, `decision_index` |
| Timing | `pre_ante`, `pre_blind_type`, `pre_stage`, `post_ante`, `post_blind_type`, `post_stage`, `next_ante`, `next_blind_type`, `next_stage`, `pre_episode_step`, `post_episode_step` |
| Raw action | `action_type`, `action_id` |
| Scoring | `score_delta`, `score_valid`, `play_count`, `score_saturated` |
| Blind outcome | `blind_cleared`, `blind_skipped`, `cleared_ante`, `cleared_blind_type`, `skipped_ante`, `skipped_blind_type` |
| Termination | `terminated`, `truncated`, `win` |
| Work | `native_transitions` |
| Blind identity | `pre_blind_instance`, `post_blind_instance`, `next_blind_instance`, `cleared_blind_instance` |

Clear/skip fields are event counts; absent event keys are -1. `native_transitions`
counts the original action plus every forced action (currently at most four).
Auto-forced transitions are CASH_OUT and SELECT_BLIND; they do not play additional
hands. Consequently at most one hand and one clear/skip occur per policy decision
under this version. Events from the original action remain present even if a later
forced transition has a fresh, empty StepResult. A future auto-play feature must
version this contract or provide all internal per-hand states and outcomes.

`score_valid` means an actual hand was played (`cards_played > 0`), including valid
zero-score Boss-blocked hands. `play_count` counts hands, not cards. The native
engine exposes i64-saturated score deltas; `score_saturated` conservatively marks
either integer boundary or a saturated aggregate. Consumers must track/filter
saturated targets separately, rather than silently presenting them as exact huge
scores. Convert integers to float64 before computing symlog; do not use normalized
RL rewards as score targets. Non-play steps have `score_valid == 0`.

## Termination and auxiliary labels

`StepResult.truncated` is set only by the external step budget after an otherwise
live transition. Natural death or victory at the same step index stays terminated.
The normal budget is MAX_STEPS; Endless uses four times that budget. A new field
`truncation_state` preserves the post-action state before the cap replaces its stage
with End and closes packs. `terminal_obs` uses this snapshot for time-limit value
bootstrapping; natural terminals use the actual terminal state. The event `post_*`
still reports the engine's End state, which serves a different purpose.

Native reward calculation also uses that pre-limit snapshot. Clearing only
`game_end` while retaining stage End would erase in-Blind PBRS potential and
change the reward of an otherwise identical live transition. External EnvInfo
and event post-state fields retain End; the reward-only state is separate. This
applies to original and auto-forced transitions.

These explicit termination and reward-state guarantees cover the native `pyo3`
`step_fast`/`step_fast_into` training paths and the Gym adapter that uses them.
The legacy gRPC and `pyo3-pyreward` adapters lack the full explicit truncation
contract and are retained for legacy inspection/differential checks. They must
not be used to infer equivalent time-limit training semantics. The 0.11 trainer
requires the native backend for supported training.

Clear and truncation may coexist: a hand can clear its Blind on the last budgeted
step. Resolve that Blind's positive outcome first, then censor unresolved outcomes.
A rollout boundary, truncation, dropped pending record, or missing later outcome
is not a negative label. Preserve pre-reset identifiers and increment the episode
sequence before returning a new observation. Start-mode archive replacements are
new episodes; if they start inside a Blind their first instance is one.

Delayed auxiliary samples are separate from the on-policy PPO rollout. If the
original environment state is not restored during resume, unresolved old-episode
records must be censored and discarded, never attached to a fresh episode.

## Regression and mutation coverage

The native Rust `event_tests` exercise event-disabled/enabled trajectory and RNG
parity, forced clear preservation, valid zero scores, explicit terminal reasons,
pre-reset terminal state, repeated Ante identities, forced Boss entry, and a clear
coexisting with truncation. Python `test_training_events.py` checks both batch
interfaces, event buffer shapes, explicit resets, and 800 decisions per path.
It also compares a real seed-7, 108-point hand at steps 1499 and 1500 against the
Python reward calculator: PBRS reward must be 0.3564 in both cases, while only the
second transition is truncated. Bootstrap observations differ only in elapsed
step count; external terminal metadata remains End.

The PyO3 crate's default `extension-module` feature is retained for wheels. For
Rust unit tests, use `cargo test --manifest-path rust-engine/py/Cargo.toml
--no-default-features --lib event_tests` so the test executable links libpython.
Relocated Python installations may additionally need their real lib directory in
`LIBRARY_PATH`/`LD_LIBRARY_PATH`.

Important production mutants to run in isolated copies:

| Mutant | Detecting regression |
|---|---|
| Never set `StepResult.truncated` | `v011_explicit_step_limit_reason_respects_endless_budget` |
| Use normal budget for Endless | same test, checks live step 1500 and true cap 6000 |
| Derive truncation from done + cap instead of explicit reason | `terminal_event_is_before_autoreset_and_has_explicit_reason` natural loss case |
| Replace terminal bootstrap snapshot with End state | same test, terminal observation assertion |
| Drop the original clear after forced CASH_OUT | `clear_is_preserved_across_forced_cash_out` |
| Require positive score instead of a played hand | `zero_score_is_a_valid_play_and_skip_is_not_clear` |
| Fail to advance/reset episode sequence | terminal event test and Python explicit reset test |
| Reset Blind identity to a display Ante/type key | `repeated_ante_blind_has_a_new_instance` |
| Omit Blind identity increment on forced entry | `forced_boss_entry_gets_a_unique_instance` |
| Drop clear when truncated | `clear_at_time_limit_retains_both_events` |
| Calculate PBRS from End instead of the pre-limit reward state | `pbrs_time_limit_reward_uses_the_live_post_action_state` |
