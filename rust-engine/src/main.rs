#![allow(dead_code)]

use std::env;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use rayon::prelude::*;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tonic::{Request, Response, Status, Streaming};

use joker_env::game::{
    calculate_shop_quality, GameEnd, Stage, ACTION_MASK_SIZE, ACTION_TYPE_SELECT, OBS_SIZE,
};
use joker_env::proto::joker_env_server::{JokerEnv, JokerEnvServer};
use joker_env::proto::{
    stream_request, stream_response, Action, EnvInfo, GetSpecRequest, GetSpecResponse, Observation,
    ResetRequest, ResetResponse, StepBatchRequest, StepBatchResponse, StepRequest, StepResponse,
    StreamRequest, StreamResponse, TensorSpec,
};
use joker_env::service::{
    action_mask_from_state, calculate_hand_potential, execute_step_logic, observation_from_state,
    EnvState, StepResult,
};

fn build_step_response(state: &EnvState, result: &StepResult, action_type: i32) -> StepResponse {
    let features = observation_from_state(state);
    let action_mask = action_mask_from_state(state, result.done);

    let observation = Observation {
        features: Some(features),
        action_mask: Some(action_mask),
    };

    let (flush_pot, straight_pot, pairs_pot) = calculate_hand_potential(&state.hand);
    let blind_target = state.required_score();
    let expected_per_play = blind_target as f32 / 4.0;
    let score_efficiency = if expected_per_play > 0.0 && result.score_delta > 0 {
        result.score_delta as f32 / expected_per_play
    } else {
        0.0
    };

    let game_end = match state.stage {
        Stage::End(GameEnd::Win) => 1,
        Stage::End(GameEnd::Lose) => 2,
        _ => 0,
    };

    let info = EnvInfo {
        episode_step: state.episode_step,
        chips: state.score,
        mult: 1,
        blind_target,
        ante: state.ante.to_int(),
        stage: match state.stage {
            Stage::PreBlind => 0,
            Stage::Blind => 1,
            Stage::PostBlind => 2,
            Stage::Shop => 3,
            Stage::End(_) => 4,
        },
        blind_type: state.blind_type.map(|b| b.to_int()).unwrap_or(-1),
        plays_left: state.plays_left,
        discards_left: state.discards_left,
        money: state.money as i32,
        score_delta: result.score_delta,
        money_delta: result.money_delta as i32,
        last_action_type: action_type,
        last_action_cost: result.action_cost as i32,
        joker_count: state.jokers.len() as i32,
        joker_slot_limit: state.effective_joker_slot_limit() as i32,
        game_end,
        blind_cleared: result.blind_cleared,
        cards_played: result.cards_played,
        cards_discarded: result.cards_discarded,
        hand_type: result.hand_type_id,
        tag_id: state.last_tag_id,
        consumable_id: state.last_consumable_id,
        joker_sold_id: state.last_sold_joker_id,
        best_shop_joker_cost: state
            .shop
            .items
            .iter()
            .map(|item| item.cost as i32)
            .max()
            .unwrap_or(0),
        flush_potential: flush_pot,
        straight_potential: straight_pot,
        pairs_potential: pairs_pot,
        joker_chip_contrib: result.joker_chip_contrib,
        joker_mult_contrib: result.joker_mult_contrib,
        joker_xmult_contrib: result.joker_xmult_contrib,
        score_efficiency,
        boss_blind_id: state.boss_blind.map(|b| b.to_int()).unwrap_or(-1),
        shop_quality_score: calculate_shop_quality(&state.shop, &state.jokers),
        reroll_count_this_shop: state.shop.reroll_count,
    };

    StepResponse {
        observation: Some(observation),
        reward: 0.0,
        done: result.done,
        info: Some(info),
    }
}

fn build_reset_response(state: &EnvState, session_id: u64) -> ResetResponse {
    let observation = Observation {
        features: Some(observation_from_state(state)),
        action_mask: Some(action_mask_from_state(state, false)),
    };
    let (flush_pot, straight_pot, pairs_pot) = calculate_hand_potential(&state.hand);
    let info = EnvInfo {
        episode_step: state.episode_step,
        chips: state.score,
        mult: 1,
        blind_target: state.required_score(),
        ante: state.ante.to_int(),
        stage: 0,
        blind_type: -1,
        plays_left: state.plays_left,
        discards_left: state.discards_left,
        money: state.money as i32,
        score_delta: 0,
        money_delta: 0,
        last_action_type: -1,
        last_action_cost: 0,
        joker_count: state.jokers.len() as i32,
        joker_slot_limit: state.effective_joker_slot_limit() as i32,
        game_end: 0,
        blind_cleared: false,
        cards_played: 0,
        cards_discarded: 0,
        hand_type: -1,
        tag_id: -1,
        consumable_id: -1,
        joker_sold_id: -1,
        best_shop_joker_cost: state
            .shop
            .items
            .iter()
            .map(|item| item.cost as i32)
            .max()
            .unwrap_or(0),
        flush_potential: flush_pot,
        straight_potential: straight_pot,
        pairs_potential: pairs_pot,
        boss_blind_id: -1,
        ..Default::default()
    };
    ResetResponse {
        observation: Some(observation),
        info: Some(info),
        session_id,
    }
}

const SESSION_TTL: Duration = Duration::from_secs(30 * 60);

struct Session {
    state: EnvState,
    last_accessed: Instant,
}

impl Session {
    fn new(state: EnvState) -> Self {
        Self {
            state,
            last_accessed: Instant::now(),
        }
    }

    fn touch(&mut self) {
        self.last_accessed = Instant::now();
    }

    fn is_stale(&self) -> bool {
        self.last_accessed.elapsed() > SESSION_TTL
    }
}

impl std::ops::Deref for Session {
    type Target = EnvState;
    fn deref(&self) -> &EnvState {
        &self.state
    }
}

impl std::ops::DerefMut for Session {
    fn deref_mut(&mut self) -> &mut EnvState {
        &mut self.state
    }
}

struct EnvService {
    games: std::sync::Arc<DashMap<u64, Session>>,
    next_session_id: std::sync::Arc<AtomicU64>,
    profile_every: u64,
    profile_counter: AtomicU64,
}

impl Default for EnvService {
    fn default() -> Self {
        let profile_every = env::var("JOKER_PROFILE_EVERY")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);

        Self {
            games: std::sync::Arc::new(DashMap::new()),
            next_session_id: std::sync::Arc::new(AtomicU64::new(1)),
            profile_every,
            profile_counter: AtomicU64::new(0),
        }
    }
}

impl EnvService {
    fn get_or_create_game(&self, session_id: u64, seed: u64) -> Result<u64, Status> {
        if session_id == 0 {
            self.cleanup_stale_sessions();
            let new_id = self.next_session_id.fetch_add(1, Ordering::SeqCst);
            self.games.insert(new_id, Session::new(EnvState::new(seed)));
            Ok(new_id)
        } else {
            self.games
                .insert(session_id, Session::new(EnvState::new(seed)));
            Ok(session_id)
        }
    }

    fn cleanup_stale_sessions(&self) {
        self.games.retain(|_id, session| !session.is_stale());
    }
}

#[tonic::async_trait]
impl JokerEnv for EnvService {
    async fn reset(
        &self,
        request: Request<ResetRequest>,
    ) -> Result<Response<ResetResponse>, Status> {
        let req = request.into_inner();
        let session_id = self.get_or_create_game(req.session_id, req.seed)?;
        let state = self
            .games
            .get(&session_id)
            .ok_or_else(|| Status::internal("session not found"))?;
        Ok(Response::new(build_reset_response(&state, session_id)))
    }

    async fn step(&self, request: Request<StepRequest>) -> Result<Response<StepResponse>, Status> {
        let req = request.into_inner();
        let session_id = req.session_id;
        let action = req.action.unwrap_or(Action {
            action_id: 0,
            params: vec![],
            action_type: ACTION_TYPE_SELECT,
        });

        let mut state = self.games.get_mut(&session_id).ok_or_else(|| {
            Status::not_found(format!("session {} not found, call Reset first", session_id))
        })?;
        state.touch();

        let do_profile = self.profile_every > 0
            && (self.profile_counter.fetch_add(1, Ordering::Relaxed) + 1) % self.profile_every == 0;
        let t0 = if do_profile { Some(Instant::now()) } else { None };

        let action_type = action.action_type;
        let action_id = action.action_id as u32;
        let result = execute_step_logic(&mut state, action_type, action_id, &action.params);

        if let Some(t0) = t0 {
            println!(
                "PROFILE step={} session={} total={:?}",
                state.episode_step,
                session_id,
                t0.elapsed()
            );
        }

        Ok(Response::new(build_step_response(
            &state,
            &result,
            action_type,
        )))
    }

    async fn step_batch(
        &self,
        request: Request<StepBatchRequest>,
    ) -> Result<Response<StepBatchResponse>, Status> {
        let req = request.into_inner();
        let games = &self.games;

        let responses: Vec<Result<StepResponse, Status>> = req
            .requests
            .into_par_iter()
            .map(|step_req| {
                let session_id = step_req.session_id;
                let action = step_req.action.unwrap_or(Action {
                    action_id: 0,
                    params: vec![],
                    action_type: ACTION_TYPE_SELECT,
                });

                let mut state = games.get_mut(&session_id).ok_or_else(|| {
                    Status::not_found(format!(
                        "session {} not found, call Reset first",
                        session_id
                    ))
                })?;
                state.touch();

                let action_type = action.action_type;
                let action_id = action.action_id as u32;
                let result = execute_step_logic(&mut state, action_type, action_id, &action.params);
                Ok(build_step_response(&state, &result, action_type))
            })
            .collect();

        let responses: Vec<StepResponse> =
            responses.into_iter().collect::<Result<Vec<_>, Status>>()?;
        Ok(Response::new(StepBatchResponse { responses }))
    }

    async fn get_spec(
        &self,
        _request: Request<GetSpecRequest>,
    ) -> Result<Response<GetSpecResponse>, Status> {
        Ok(Response::new(GetSpecResponse {
            observation: Some(TensorSpec {
                shape: vec![OBS_SIZE],
                dtype: "f32".to_string(),
            }),
            action_mask: Some(TensorSpec {
                shape: vec![ACTION_MASK_SIZE],
                dtype: "f32".to_string(),
            }),
            action_space: ACTION_MASK_SIZE,
        }))
    }

    type TrainingStreamStream =
        Pin<Box<dyn tokio_stream::Stream<Item = Result<StreamResponse, Status>> + Send>>;

    async fn training_stream(
        &self,
        request: Request<Streaming<StreamRequest>>,
    ) -> Result<Response<Self::TrainingStreamStream>, Status> {
        let mut in_stream = request.into_inner();
        let (tx, rx) = mpsc::channel(128);
        let games = self.games.clone();
        let next_session_id = self.next_session_id.clone();
        let profile_every = self.profile_every;
        let profile_counter = std::sync::Arc::new(AtomicU64::new(0));

        tokio::spawn(async move {
            while let Some(result) = in_stream.next().await {
                match result {
                    Ok(req) => {
                        let response = match req.request_type {
                            Some(stream_request::RequestType::Reset(reset_req)) => {
                                let seed = reset_req.seed;
                                let session_id = if reset_req.session_id == 0 {
                                    let new_id = next_session_id.fetch_add(1, Ordering::SeqCst);
                                    games.insert(new_id, Session::new(EnvState::new(seed)));
                                    new_id
                                } else {
                                    games.insert(
                                        reset_req.session_id,
                                        Session::new(EnvState::new(seed)),
                                    );
                                    reset_req.session_id
                                };

                                let Some(state) = games.get(&session_id) else {
                                    let _ = tx
                                        .send(Err(Status::internal("session not found")))
                                        .await;
                                    break;
                                };
                                StreamResponse {
                                    response_type: Some(stream_response::ResponseType::Reset(
                                        build_reset_response(&state, session_id),
                                    )),
                                }
                            }
                            Some(stream_request::RequestType::Step(step_req)) => {
                                let session_id = step_req.session_id;
                                let action = step_req.action.unwrap_or(Action {
                                    action_id: 0,
                                    params: vec![],
                                    action_type: ACTION_TYPE_SELECT,
                                });

                                let Some(mut state) = games.get_mut(&session_id) else {
                                    let _ = tx
                                        .send(Err(Status::not_found(format!(
                                            "session {} not found",
                                            session_id
                                        ))))
                                        .await;
                                    continue;
                                };
                                state.touch();

                                let do_profile = profile_every > 0
                                    && (profile_counter.fetch_add(1, Ordering::Relaxed) + 1)
                                        % profile_every
                                        == 0;
                                let t0 = if do_profile { Some(Instant::now()) } else { None };

                                let action_type = action.action_type;
                                let action_id = action.action_id as u32;
                                let result = execute_step_logic(
                                    &mut state,
                                    action_type,
                                    action_id,
                                    &action.params,
                                );
                                let step_response =
                                    build_step_response(&state, &result, action_type);

                                if let Some(t0) = t0 {
                                    println!(
                                        "PROFILE_STREAM step={} session={} total={:?}",
                                        state.episode_step,
                                        session_id,
                                        t0.elapsed()
                                    );
                                }

                                StreamResponse {
                                    response_type: Some(stream_response::ResponseType::Step(
                                        step_response,
                                    )),
                                }
                            }
                            None => continue,
                        };

                        if tx.send(Ok(response)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                        break;
                    }
                }
            }
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut port: u16 = 50051;

    let mut i = 1;
    while i < args.len() {
        if (args[i] == "--port" || args[i] == "-p") && i + 1 < args.len() {
            port = args[i + 1].parse().unwrap_or(50051);
            i += 1;
        }
        i += 1;
    }

    let addr = format!("127.0.0.1:{}", port).parse()?;
    let env = EnvService::default();

    println!("JokerEnv gRPC server listening on {}", addr);
    println!("Full game flow enabled: PreBlind -> Blind -> PostBlind -> Shop -> ...");

    tonic::transport::Server::builder()
        .add_service(JokerEnvServer::new(env))
        .serve(addr)
        .await?;

    Ok(())
}
