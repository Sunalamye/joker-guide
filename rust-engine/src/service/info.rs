//! EnvInfo 組裝（gRPC 服務與 PyO3 模組共用，確保兩條路徑回傳的資訊完全一致）

use crate::game::{calculate_shop_quality, GameEnd, Stage};
use crate::proto::EnvInfo;
use crate::service::{calculate_hand_potential, EnvState, StepResult};

/// 單步結果 → EnvInfo（完整版）
pub fn step_env_info(state: &EnvState, result: &StepResult, action_type: i32) -> EnvInfo {
    step_env_info_fast(state, result, action_type, true, true)
}

/// 0.10 快速版：當獎勵設定不啟用 discard / shop / skip_blind 塑形時，直接跳過高耗時的
/// calculate_hand_potential 與 calculate_shop_quality（與完整版在零權重通道下逐位元相同）
pub fn step_env_info_fast(
    state: &EnvState,
    result: &StepResult,
    action_type: i32,
    need_hand_pot: bool,
    need_shop_qual: bool,
) -> EnvInfo {
    let (flush_pot, straight_pot, pairs_pot) = if need_hand_pot {
        calculate_hand_potential(&state.hand)
    } else {
        (0.0, 0.0, 0.0)
    };
    // proto 是 int64：f64 轉整數時飽和（無限大 → i64::MAX）
    let blind_target = state.required_score() as i64;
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

    EnvInfo {
        episode_step: state.episode_step,
        chips: state.score as i64,
        mult: 1,
        blind_target,
        ante: state.ante_num(),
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
        // 0.6/0.8：PLAY_BEST / DISCARD_BEST 就是選好牌再出牌／棄牌，分別回報成 PLAY / DISCARD
        last_action_type: if action_type == crate::game::ACTION_TYPE_PLAY_BEST {
            crate::game::ACTION_TYPE_PLAY
        } else if action_type == crate::game::ACTION_TYPE_DISCARD_BEST {
            crate::game::ACTION_TYPE_DISCARD
        } else {
            action_type
        },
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
        joker_bought_id: state.last_bought_joker_id,
        best_shop_joker_cost: if need_shop_qual {
            state
                .shop
                .items
                .iter()
                .filter(|item| item.is_joker())
                .map(|item| item.cost as i32)
                .max()
                .unwrap_or(0)
        } else {
            0
        },
        flush_potential: flush_pot,
        straight_potential: straight_pot,
        pairs_potential: pairs_pot,
        joker_chip_contrib: result.joker_chip_contrib,
        joker_mult_contrib: result.joker_mult_contrib,
        joker_xmult_contrib: result.joker_xmult_contrib,
        score_efficiency,
        boss_blind_id: state.boss_blind.map(|b| b.to_int()).unwrap_or(-1),
        shop_quality_score: if need_shop_qual {
            calculate_shop_quality(&state.shop, &state.jokers)
        } else {
            0.0
        },
        reroll_count_this_shop: state.shop.reroll_count,
        shop_item_bought: state.last_bought as i32,
    }
}

/// Reset 後的 EnvInfo
pub fn reset_env_info(state: &EnvState) -> EnvInfo {
    let (flush_pot, straight_pot, pairs_pot) = calculate_hand_potential(&state.hand);
    EnvInfo {
        episode_step: state.episode_step,
        chips: state.score as i64,
        mult: 1,
        blind_target: state.required_score() as i64,
        ante: state.ante_num(),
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
        joker_bought_id: -1,
        // reset 時商店還沒開：best_shop_joker_cost 等其他欄位是 0（Default）
        flush_potential: flush_pot,
        straight_potential: straight_pot,
        pairs_potential: pairs_pot,
        boss_blind_id: -1,
        ..Default::default()
    }
}
