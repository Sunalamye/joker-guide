from __future__ import annotations

from typing import Any, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

import gymnasium as gym
import numpy as np
import os
import time
from gymnasium import spaces

from joker_env.client import JokerEnvClient, StreamingJokerClient
from joker_env.reward import RewardCalculator


# ============================================================================
# 常量定義 (需與 Rust 端保持一致)
# ============================================================================

# 版面與動作常數全部來自 Rust（obs_schema.py 由 scripts/gen_obs_schema.py 產生）
from joker_env.obs_schema import (  # noqa: E402
    ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_BUY_VOUCHER,
    ACTION_TYPE_CASH_OUT,
    ACTION_TYPE_COUNT,
    ACTION_TYPE_DISCARD,
    ACTION_TYPE_DISCARD_BEST,
    ACTION_TYPE_NAMES,
    ACTION_TYPE_NEXT_ROUND,
    ACTION_TYPE_PICK_PACK_CARD,
    ACTION_TYPE_PLAY,
    ACTION_TYPE_PLAY_BEST,
    ACTION_TYPE_REROLL,
    ACTION_TYPE_REROLL_BOSS,
    ACTION_TYPE_SELECT,
    ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_CONSUMABLE,
    ACTION_TYPE_SELL_JOKER,
    ACTION_TYPE_SKIP_BLIND,
    ACTION_TYPE_SKIP_PACK,
    ACTION_TYPE_USE_CONSUMABLE,
    COMPACT_SIZE,
    CONSUMABLE_SLOT_COUNT,
    FULL_SIZE,
    HAND_SIZE,
    JOKER_SLOTS,
    PACK_SLOTS,
    SCALAR_COUNT,
    SHOP_JOKER_COUNT,
    SHOP_PACK_COUNT,
    SHOP_VOUCHER_COUNT,
)
from joker_env.obs_layout import (  # noqa: E402
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    GROUPS,
    group_shape,
    parse_action as _parse_action,
    split_observation as _split_observation,
)

MAX_SELECTED = 5  # 最多選擇 5 張打出
TOTAL_OBS_SIZE = FULL_SIZE

# HSM-13: 與 rust-engine/src/game/constants.rs MAX_STEPS 一致。
# 步數上限結束的局是「時間截斷」而非「輸」：不給失敗懲罰，並以 truncated 回報讓 PPO bootstrap value。
MAX_EPISODE_STEPS = 1500
GAME_END_LOSE_CODE = 2


def apply_step_limit_truncation(info: Dict[str, Any], done: bool) -> bool:
    """若本局因 MAX_STEPS 結束，將 info 改寫為非終局並回傳 True（truncated）。"""
    if (
        done
        and int(info.get("game_end", 0)) == GAME_END_LOSE_CODE
        and int(info.get("episode_step", 0)) >= MAX_EPISODE_STEPS
    ):
        info["game_end"] = 0
        info["step_limit_truncated"] = True
        return True
    return False
# Scalar 索引（rust-engine/src/service/observation.rs write_scalars）
SCALAR_IDX_SCORE_PROGRESS = 0
SCALAR_IDX_ANTE = 1
SCALAR_IDX_BLIND_TYPE = 2
SCALAR_IDX_STAGE = 3
SCALAR_IDX_PLAYS_LEFT = 4
SCALAR_IDX_DISCARDS_LEFT = 5
SCALAR_IDX_MONEY = 6
SCALAR_IDX_REWARD = 7
SCALAR_IDX_DECK_RATIO = 8
SCALAR_IDX_JOKER_USAGE = 9
SCALAR_IDX_ROUND = 10
SCALAR_IDX_STEP = 11
SCALAR_IDX_BOSS_BLIND = 12
SCALAR_IDX_CONSUMABLE_USAGE = 13
SCALAR_IDX_VOUCHER_PROGRESS = 14
SCALAR_IDX_HAND_LEVEL = 15  # 15..27 = 13 hand levels
SCALAR_IDX_TAG_COUNT = 28
SCALAR_IDX_ENDLESS_MODE = 29
SCALAR_IDX_ENDLESS_ANTE = 30
SCALAR_IDX_REROLL_COST = 31
SCALAR_IDX_PACK_CHOOSE_LEFT = 32
SCALAR_IDX_CAN_REROLL_BOSS = 33

# Stage 常量
STAGE_PRE_BLIND = 0
STAGE_BLIND = 1
STAGE_POST_BLIND = 2
STAGE_SHOP = 3
STAGE_END = 4



# ============================================================================
# Episode Metrics 追蹤系統
# ============================================================================

@dataclass
class EpisodeMetrics:
    """追蹤單個 episode 的詳細統計"""

    # 基礎結果
    won: bool = False
    final_ante: int = 1
    final_round: int = 0
    total_steps: int = 0
    total_reward: float = 0.0

    # 經濟統計
    max_money: int = 0
    total_money_earned: int = 0
    total_money_spent: int = 0
    final_money: int = 0

    # Joker 統計
    max_jokers: int = 0
    jokers_bought: int = 0
    jokers_sold: int = 0

    # Blind 統計
    blinds_attempted: int = 0
    blinds_cleared: int = 0
    blinds_skipped: int = 0
    boss_blinds_cleared: int = 0

    # 動作統計
    action_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))

    # 階段時間分布
    steps_in_blind: int = 0
    steps_in_shop: int = 0
    steps_in_pre_blind: int = 0

    # 商店統計
    shop_visits: int = 0
    rerolls_used: int = 0
    vouchers_bought: int = 0
    packs_bought: int = 0
    consumables_used: int = 0

    # 出牌統計
    plays_made: int = 0
    discards_made: int = 0
    avg_cards_per_play: float = 0.0
    total_cards_played: int = 0

    # 獎勵來源分解
    reward_from_play: float = 0.0
    reward_from_blind_clear: float = 0.0
    reward_from_shop: float = 0.0
    reward_from_skip: float = 0.0
    reward_from_game_end: float = 0.0

    # 分數統計
    max_score_in_blind: int = 0
    total_score: int = 0

    # 追蹤用的內部狀態
    _prev_stage: int = -1
    _prev_ante: int = 1
    _prev_money: int = 0
    _prev_score: int = 0
    _prev_joker_count: int = 0
    _in_blind_start_score: int = 0

    def update_from_step(
        self,
        info: Dict[str, Any],
        scalars: np.ndarray,
        action_type: int,
        reward: float,
        done: bool,
    ):
        """根據 gRPC info + observation 更新統計"""
        # 優先使用 gRPC info（真實值），不足時再從 scalars 估算
        ante = int(info.get("ante", 1)) or 1
        stage = int(info.get("stage", STAGE_PRE_BLIND))
        money = int(info.get("money", 0))
        score = int(info.get("chips", 0))
        joker_count = int(info.get("joker_count", 0))
        blind_type = int(info.get("blind_type", -1))
        game_end = int(info.get("game_end", 0))
        round_num = int(scalars[SCALAR_IDX_ROUND] * 24 + 0.5) if scalars.size > SCALAR_IDX_ROUND else 0

        self.total_steps += 1
        self.total_reward += reward

        # 更新動作計數
        if 0 <= action_type < ACTION_TYPE_COUNT:
            self.action_counts[action_type] += 1

        # 階段時間追蹤
        if stage == STAGE_BLIND:
            self.steps_in_blind += 1
        elif stage == STAGE_SHOP:
            self.steps_in_shop += 1
        elif stage == STAGE_PRE_BLIND:
            self.steps_in_pre_blind += 1

        # 經濟追蹤
        self.max_money = max(self.max_money, money)
        if money > self._prev_money:
            self.total_money_earned += money - self._prev_money
        elif money < self._prev_money:
            self.total_money_spent += self._prev_money - money

        # Joker 追蹤
        self.max_jokers = max(self.max_jokers, joker_count)

        # 動作特定統計（0.6 的 PLAY_BEST / 0.8 的 DISCARD_BEST 巨集分別是一次出牌／棄牌）
        if action_type == ACTION_TYPE_PLAY_BEST:
            action_type = ACTION_TYPE_PLAY
        elif action_type == ACTION_TYPE_DISCARD_BEST:
            action_type = ACTION_TYPE_DISCARD
        if action_type == ACTION_TYPE_PLAY:
            self.plays_made += 1
            cards_played = int(info.get("cards_played", 0))
            if cards_played > 0:
                self.total_cards_played += cards_played
        elif action_type == ACTION_TYPE_DISCARD:
            self.discards_made += 1
        elif action_type == ACTION_TYPE_BUY_JOKER:
            if joker_count > self._prev_joker_count:
                self.jokers_bought += 1
        elif action_type == ACTION_TYPE_SELL_JOKER:
            if joker_count < self._prev_joker_count:
                self.jokers_sold += 1
        elif action_type == ACTION_TYPE_REROLL:
            # Fix: 只有金幣減少時才計數（表示 reroll 成功執行）
            money_delta = int(info.get("money_delta", 0))
            if money_delta < 0:
                self.rerolls_used += 1
        elif action_type == ACTION_TYPE_SKIP_BLIND:
            self.blinds_skipped += 1
            self.reward_from_skip += max(0, reward)
        elif action_type == ACTION_TYPE_USE_CONSUMABLE:
            # Fix: 只有 consumable_id >= 0 時才計數（表示實際使用了消耗品）
            consumable_id = int(info.get("consumable_id", -1))
            if consumable_id >= 0:
                self.consumables_used += 1
        elif action_type == ACTION_TYPE_BUY_VOUCHER:
            # Fix: 只有 money_delta < 0 時才計數（表示購買成功）
            money_delta = int(info.get("money_delta", 0))
            if money_delta < 0:
                self.vouchers_bought += 1
        elif action_type == ACTION_TYPE_BUY_PACK:
            # Fix: 只有 money_delta < 0 時才計數（表示購買成功）
            money_delta = int(info.get("money_delta", 0))
            if money_delta < 0:
                self.packs_bought += 1

        # 階段轉換檢測
        if self._prev_stage != stage:
            # 進入 Blind
            if stage == STAGE_BLIND and self._prev_stage != STAGE_BLIND:
                self.blinds_attempted += 1
                self._in_blind_start_score = score

            # 離開 Blind（進入 PostBlind = 過關）
            if self._prev_stage == STAGE_BLIND and stage == STAGE_POST_BLIND:
                self.blinds_cleared += 1
                blind_score = score - self._in_blind_start_score
                self.max_score_in_blind = max(self.max_score_in_blind, blind_score)
                self.total_score += blind_score
                # Boss Blind 檢測
                if blind_type == 2:  # Boss
                    self.boss_blinds_cleared += 1

            # 進入商店
            if stage == STAGE_SHOP:
                self.shop_visits += 1

            self._prev_stage = stage

        # Ante 進度追蹤
        if ante > self._prev_ante:
            self._prev_ante = ante

        # 獎勵來源分解（啟發式）
        if action_type == ACTION_TYPE_PLAY and reward > 0:
            self.reward_from_play += reward
        elif stage == STAGE_POST_BLIND and reward > 0.2:
            self.reward_from_blind_clear += reward
        elif stage == STAGE_SHOP and abs(reward) > 0.01:
            self.reward_from_shop += reward

        # 更新 prev 狀態
        self._prev_money = money
        self._prev_score = score
        self._prev_joker_count = joker_count

        # 最終狀態
        if done:
            self.final_ante = ante
            self.final_round = round_num
            self.final_money = money
            # 判斷勝負：以 game_end 為準
            self.won = game_end == 1
            self.reward_from_game_end = reward if abs(reward) > 0.3 else 0

            # 計算平均出牌數
            if self.plays_made > 0:
                self.avg_cards_per_play = self.total_cards_played / self.plays_made

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典格式，用於 info"""
        action_dist = {
            ACTION_TYPE_NAMES[k]: v
            for k, v in self.action_counts.items()
            if k < len(ACTION_TYPE_NAMES)
        }

        return {
            # 基礎結果
            "episode/won": int(self.won),
            "episode/final_ante": self.final_ante,
            "episode/final_round": self.final_round,
            "episode/total_steps": self.total_steps,
            "episode/total_reward": self.total_reward,

            # 進度指標
            "progress/blind_clear_rate": self.blinds_cleared / max(1, self.blinds_attempted),
            "progress/boss_clear_rate": self.boss_blinds_cleared / max(1, self.blinds_cleared),
            "progress/skip_rate": self.blinds_skipped / max(1, self.blinds_attempted + self.blinds_skipped),

            # 經濟指標
            "economy/max_money": self.max_money,
            "economy/total_earned": self.total_money_earned,
            "economy/total_spent": self.total_money_spent,
            "economy/final_money": self.final_money,
            "economy/efficiency": self.total_money_spent / max(1, self.total_money_earned),

            # Joker 指標
            "joker/max_count": self.max_jokers,
            "joker/bought": self.jokers_bought,
            "joker/sold": self.jokers_sold,
            "joker/net": self.jokers_bought - self.jokers_sold,

            # 商店行為
            "shop/visits": self.shop_visits,
            "shop/rerolls": self.rerolls_used,
            "shop/rerolls_per_visit": self.rerolls_used / max(1, self.shop_visits),
            "shop/vouchers_bought": self.vouchers_bought,
            "shop/packs_bought": self.packs_bought,
            "shop/consumables_used": self.consumables_used,

            # 出牌行為
            "play/total_plays": self.plays_made,
            "play/total_discards": self.discards_made,
            "play/discard_ratio": self.discards_made / max(1, self.plays_made),

            # 時間分布
            "time/pct_in_blind": self.steps_in_blind / max(1, self.total_steps),
            "time/pct_in_shop": self.steps_in_shop / max(1, self.total_steps),
            "time/pct_in_pre_blind": self.steps_in_pre_blind / max(1, self.total_steps),

            # 獎勵分解
            "reward/from_play": self.reward_from_play,
            "reward/from_blind_clear": self.reward_from_blind_clear,
            "reward/from_shop": self.reward_from_shop,
            "reward/from_skip": self.reward_from_skip,
            "reward/from_game_end": self.reward_from_game_end,

            # 分數
            "score/max_in_blind": self.max_score_in_blind,
            "score/total": self.total_score,

            # 動作分布
            **{f"action/{k}": v for k, v in action_dist.items()},
        }


@dataclass
class AggregatedMetrics:
    """聚合多個 episode 的統計"""

    episodes: int = 0
    wins: int = 0
    total_reward: float = 0.0
    total_ante: int = 0
    total_rounds: int = 0
    total_blinds_cleared: int = 0
    total_blinds_attempted: int = 0
    total_boss_cleared: int = 0
    total_money_earned: int = 0
    total_jokers_bought: int = 0
    total_plays: int = 0
    total_discards: int = 0
    total_skips: int = 0
    total_rerolls: int = 0

    # 用於計算移動平均
    recent_wins: list = field(default_factory=list)
    recent_antes: list = field(default_factory=list)
    recent_rewards: list = field(default_factory=list)
    window_size: int = 100

    def update(self, metrics: EpisodeMetrics):
        """用新 episode 的統計更新聚合"""
        self.episodes += 1
        self.wins += int(metrics.won)
        self.total_reward += metrics.total_reward
        self.total_ante += metrics.final_ante
        self.total_rounds += metrics.final_round
        self.total_blinds_cleared += metrics.blinds_cleared
        self.total_blinds_attempted += metrics.blinds_attempted
        self.total_boss_cleared += metrics.boss_blinds_cleared
        self.total_money_earned += metrics.total_money_earned
        self.total_jokers_bought += metrics.jokers_bought
        self.total_plays += metrics.plays_made
        self.total_discards += metrics.discards_made
        self.total_skips += metrics.blinds_skipped
        self.total_rerolls += metrics.rerolls_used

        # 更新移動窗口
        self.recent_wins.append(int(metrics.won))
        self.recent_antes.append(metrics.final_ante)
        self.recent_rewards.append(metrics.total_reward)

        if len(self.recent_wins) > self.window_size:
            self.recent_wins.pop(0)
            self.recent_antes.pop(0)
            self.recent_rewards.pop(0)

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典格式"""
        n = max(1, self.episodes)
        recent_n = max(1, len(self.recent_wins))

        return {
            # 總體統計
            "agg/episodes": self.episodes,
            "agg/win_rate": self.wins / n,
            "agg/avg_reward": self.total_reward / n,
            "agg/avg_ante": self.total_ante / n,
            "agg/avg_rounds": self.total_rounds / n,

            # 移動平均（最近 N 局）
            "recent/win_rate": sum(self.recent_wins) / recent_n,
            "recent/avg_ante": sum(self.recent_antes) / recent_n,
            "recent/avg_reward": sum(self.recent_rewards) / recent_n,

            # 行為統計
            "agg/blind_clear_rate": self.total_blinds_cleared / max(1, self.total_blinds_attempted),
            "agg/boss_clear_rate": self.total_boss_cleared / max(1, self.total_blinds_cleared),
            "agg/skip_rate": self.total_skips / max(1, self.total_blinds_attempted + self.total_skips),
            "agg/avg_jokers_bought": self.total_jokers_bought / n,
            "agg/avg_rerolls": self.total_rerolls / n,
            "agg/discard_ratio": self.total_discards / max(1, self.total_plays),
        }


def _resolve_reset_seed(
    rng: Optional[np.random.Generator], seed: Optional[int]
) -> Tuple[Optional[np.random.Generator], int]:
    """解析 reset seed：未指定時回傳 0 交由 Rust 使用 OS entropy；指定非零 seed 時產生可重現序列。"""
    if seed is not None:
        if seed == 0:
            return None, 0
        rng = np.random.default_rng(seed)
    if rng is not None:
        return rng, int(rng.integers(1, (1 << 63) - 1))
    return None, 0


class JokerGymEnv(gym.Env):
    """簡化的 Gym 環境，使用扁平化 observation，支援詳細 metrics 追蹤

    預設使用 StreamingJokerClient 以獲得低延遲（~0.1-0.4 ms/step）。
    """

    metadata = {"render_modes": []}

    def __init__(self, address: str = "127.0.0.1:50051", track_metrics: bool = True) -> None:
        self._client = StreamingJokerClient(address)
        spec = self._client.get_spec()

        obs_shape = tuple(spec.observation.shape)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32
        )

        # Action space: MultiDiscrete 對應 action mask layout
        self.action_space = spaces.MultiDiscrete(ACTION_PARAM_SIZES)
        self._last_done = False
        self._last_obs = None
        self._rng: Optional[np.random.Generator] = None

        # 獎勵計算器（Python 端計算獎勵）
        self._reward_calculator = RewardCalculator()

        # Metrics 追蹤
        self._track_metrics = track_metrics
        self._episode_metrics: Optional[EpisodeMetrics] = None
        self._aggregated_metrics = AggregatedMetrics()
        self._last_action_type = -1
        if os.environ.get("JOKER_PROFILE_DISABLE") == "1":
            self._py_profile_every = 0
        else:
            self._py_profile_every = int(os.environ.get("JOKER_PY_PROFILE_EVERY", "0") or 0)
        self._py_profile_counter = 0

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        # 若上一局在未 terminated 狀態下被外部提前 reset（且有實際步數），才補聚合，避免重複計算
        if (
            self._episode_metrics is not None
            and self._track_metrics
            and not getattr(self, "_episode_aggregated", False)
            and self._episode_metrics.total_steps > 0
        ):
            self._aggregated_metrics.update(self._episode_metrics)

        self._rng, effective_seed = _resolve_reset_seed(self._rng, seed)
        response = self._client.reset(effective_seed)
        observation = _tensor_to_numpy(response.observation.features)
        action_mask = _tensor_to_numpy(response.observation.action_mask) if response.observation else None
        info = _info_to_dict(response.info)

        self._last_done = False
        self._last_obs = observation
        self._last_action_mask = _normalize_action_mask(action_mask)
        self._last_action_type = -1

        # 重置獎勵計算器
        self._reward_calculator.reset()

        # 開始新的 episode metrics
        if self._track_metrics:
            self._episode_metrics = EpisodeMetrics()
            self._episode_aggregated = False

        return observation, info

    def step(self, action):
        if not hasattr(self, "_py_profile_every"):
            if os.environ.get("JOKER_PROFILE_DISABLE") == "1":
                self._py_profile_every = 0
            else:
                self._py_profile_every = int(os.environ.get("JOKER_PY_PROFILE_EVERY", "0") or 0)
            self._py_profile_counter = 0
        start_ns = time.perf_counter_ns()
        action_type, card_mask = _parse_action(action)
        response = self._client.step(action_type=action_type, action_id=card_mask)
        observation = _tensor_to_numpy(response.observation.features)
        action_mask = _tensor_to_numpy(response.observation.action_mask) if response.observation else None
        info = _info_to_dict(response.info)
        terminated = response.done
        truncated = apply_step_limit_truncation(info, terminated)
        if truncated:
            terminated = False

        # Python 端計算獎勵
        reward = self._reward_calculator.calculate(info)

        self._last_done = terminated or truncated
        self._last_obs = observation
        self._last_action_mask = _normalize_action_mask(action_mask)
        self._last_action_type = action_type

        # 更新 metrics
        if self._track_metrics and self._episode_metrics is not None:
            scalars = observation[:SCALAR_COUNT]
            self._episode_metrics.update_from_step(
                info, scalars, action_type, reward, terminated or truncated
            )

            # HSM-8: episode 結束當下立即更新聚合統計，消除落後 1 局的錯位
            if terminated or truncated:
                if not getattr(self, "_episode_aggregated", False):
                    self._aggregated_metrics.update(self._episode_metrics)
                    self._episode_aggregated = True
                episode_info = self._episode_metrics.to_dict()
                info.update(episode_info)
                agg_info = self._aggregated_metrics.to_dict()
                info.update(agg_info)

        if self._py_profile_every > 0:
            self._py_profile_counter += 1
            if self._py_profile_counter % self._py_profile_every == 0:
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                print(
                    "PY_PROFILE ms={:.3f} rpc_ms={:.3f} action_type={} done={}".format(
                        elapsed_ms,
                        self._client.last_rpc_ms,
                        action_type,
                        terminated,
                    ),
                    flush=True,
                )

        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        if self._last_done:
            return np.zeros(ACTION_MASK_SIZE, dtype=bool)
        return self._last_action_mask

    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """取得聚合的 metrics（用於外部監控）"""
        return self._aggregated_metrics.to_dict()

    def get_episode_metrics(self) -> Optional[Dict[str, Any]]:
        """取得當前 episode 的 metrics"""
        if self._episode_metrics is not None:
            return self._episode_metrics.to_dict()
        return None

    def close(self) -> None:
        """關閉 gRPC streaming 連接。"""
        if hasattr(self._client, 'close'):
            self._client.close()


def dict_observation_space() -> spaces.Dict:
    """Dict 觀測：每組一個 Box（見 obs_layout.GROUPS）"""
    return spaces.Dict(
        {g: spaces.Box(low=-np.inf, high=np.inf, shape=group_shape(g), dtype=np.float32) for g in GROUPS}
    )


class JokerGymDictEnv(gym.Env):
    """使用 Dict observation 的 Gym 環境，適合訓練，支援詳細 metrics 追蹤

    預設使用 StreamingJokerClient 以獲得低延遲（~0.1-0.4 ms/step）。
    """

    metadata = {"render_modes": []}

    def __init__(self, address: str = "127.0.0.1:50051", track_metrics: bool = True) -> None:
        self._client = StreamingJokerClient(address)
        spec = self._client.get_spec()

        obs_shape = tuple(spec.observation.shape)
        if obs_shape and obs_shape[0] != TOTAL_OBS_SIZE:
            print(f"Warning: Observation size mismatch. Expected {TOTAL_OBS_SIZE}, got {obs_shape[0]}")

        self.action_space = spaces.MultiDiscrete(ACTION_PARAM_SIZES)
        self.observation_space = dict_observation_space()
        self._last_done = False
        self._last_obs = None
        self._rng: Optional[np.random.Generator] = None

        # 獎勵計算器（Python 端計算獎勵）
        self._reward_calculator = RewardCalculator()

        # Metrics 追蹤
        self._track_metrics = track_metrics
        self._episode_metrics: Optional[EpisodeMetrics] = None
        self._aggregated_metrics = AggregatedMetrics()
        self._last_action_type = -1
        if os.environ.get("JOKER_PROFILE_DISABLE") == "1":
            self._py_profile_every = 0
        else:
            self._py_profile_every = int(os.environ.get("JOKER_PY_PROFILE_EVERY", "0") or 0)
        self._py_profile_counter = 0

    def reset(
        self, *, seed: int | None = None, options: Dict[str, Any] | None = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        # 若上一局在未 terminated 狀態下被外部提前 reset（且有實際步數），才補聚合，避免重複計算
        if (
            self._episode_metrics is not None
            and self._track_metrics
            and not getattr(self, "_episode_aggregated", False)
            and self._episode_metrics.total_steps > 0
        ):
            self._aggregated_metrics.update(self._episode_metrics)

        self._rng, effective_seed = _resolve_reset_seed(self._rng, seed)
        response = self._client.reset(effective_seed)
        flat = _tensor_to_numpy(response.observation.features)
        action_mask = _tensor_to_numpy(response.observation.action_mask) if response.observation else None
        observation = _split_observation(flat)
        info = _info_to_dict(response.info)

        self._last_done = False
        self._last_obs = flat
        self._last_action_mask = _normalize_action_mask(action_mask)
        self._last_action_type = -1

        # 重置獎勵計算器
        self._reward_calculator.reset()

        # 開始新的 episode metrics
        if self._track_metrics:
            self._episode_metrics = EpisodeMetrics()
            self._episode_aggregated = False

        return observation, info

    def step(self, action):
        if not hasattr(self, "_py_profile_every"):
            if os.environ.get("JOKER_PROFILE_DISABLE") == "1":
                self._py_profile_every = 0
            else:
                self._py_profile_every = int(os.environ.get("JOKER_PY_PROFILE_EVERY", "0") or 0)
            self._py_profile_counter = 0
        start_ns = time.perf_counter_ns()
        action_type, card_mask = _parse_action(action)
        response = self._client.step(action_type=action_type, action_id=card_mask)
        flat = _tensor_to_numpy(response.observation.features)
        action_mask = _tensor_to_numpy(response.observation.action_mask) if response.observation else None
        observation = _split_observation(flat)
        info = _info_to_dict(response.info)
        terminated = response.done
        truncated = apply_step_limit_truncation(info, terminated)
        if truncated:
            terminated = False

        # Python 端計算獎勵
        reward = self._reward_calculator.calculate(info)

        self._last_done = terminated or truncated
        self._last_obs = flat
        self._last_action_mask = _normalize_action_mask(action_mask)
        self._last_action_type = action_type

        # 更新 metrics
        if self._track_metrics and self._episode_metrics is not None:
            scalars = observation["scalars"]
            self._episode_metrics.update_from_step(
                info, scalars, action_type, reward, terminated or truncated
            )

            # HSM-8: episode 結束當下立即更新聚合統計，消除落後 1 局的錯位
            if terminated or truncated:
                if not getattr(self, "_episode_aggregated", False):
                    self._aggregated_metrics.update(self._episode_metrics)
                    self._episode_aggregated = True
                episode_info = self._episode_metrics.to_dict()
                info.update(episode_info)
                agg_info = self._aggregated_metrics.to_dict()
                info.update(agg_info)

        if self._py_profile_every > 0:
            self._py_profile_counter += 1
            if self._py_profile_counter % self._py_profile_every == 0:
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                print(
                    "PY_PROFILE ms={:.3f} rpc_ms={:.3f} action_type={} done={}".format(
                        elapsed_ms,
                        self._client.last_rpc_ms,
                        action_type,
                        terminated,
                    ),
                    flush=True,
                )

        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        if self._last_done:
            return np.zeros(ACTION_MASK_SIZE, dtype=bool)
        return self._last_action_mask

    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """取得聚合的 metrics（用於外部監控）"""
        return self._aggregated_metrics.to_dict()

    def get_episode_metrics(self) -> Optional[Dict[str, Any]]:
        """取得當前 episode 的 metrics"""
        if self._episode_metrics is not None:
            return self._episode_metrics.to_dict()
        return None

    def close(self) -> None:
        """關閉 gRPC streaming 連接。"""
        if hasattr(self._client, 'close'):
            self._client.close()


# ============================================================================
# 輔助函數
# ============================================================================

def _tensor_to_numpy(tensor) -> np.ndarray:
    data = np.asarray(tensor.data, dtype=np.float32)
    if tensor.shape:
        return data.reshape(tuple(tensor.shape))
    return data


def _normalize_action_mask(mask: Optional[np.ndarray]) -> np.ndarray:
    """確保 action mask 長度一致，並轉為 bool"""
    if mask is None:
        return np.ones(ACTION_MASK_SIZE, dtype=bool)
    flat = np.asarray(mask, dtype=np.float32).flatten()
    if flat.size < ACTION_MASK_SIZE:
        flat = np.pad(flat, (0, ACTION_MASK_SIZE - flat.size))
    elif flat.size > ACTION_MASK_SIZE:
        flat = flat[:ACTION_MASK_SIZE]
    return flat > 0.5


def _info_to_dict(info) -> Dict[str, Any]:
    """從 gRPC EnvInfo 提取所有字段"""
    if info is None:
        return {}
    return {
        # 基本狀態
        "episode_step": info.episode_step,
        "chips": info.chips,
        "mult": info.mult,
        "blind_target": info.blind_target,

        # 擴展狀態 - 用於獎勵計算
        "ante": info.ante,
        "stage": info.stage,
        "blind_type": info.blind_type,
        "plays_left": info.plays_left,
        "discards_left": info.discards_left,
        "money": info.money,

        # 事件追蹤
        "score_delta": info.score_delta,
        "money_delta": info.money_delta,
        "last_action_type": info.last_action_type,
        "last_action_cost": info.last_action_cost,

        # Joker 狀態
        "joker_count": info.joker_count,
        "joker_slot_limit": info.joker_slot_limit,

        # 遊戲結束狀態
        "game_end": info.game_end,
        "blind_cleared": info.blind_cleared,

        # 動作細節
        "cards_played": info.cards_played,
        "cards_discarded": info.cards_discarded,
        "hand_type": info.hand_type,

        # Skip Blind 相關
        "tag_id": info.tag_id,

        # 消耗品相關
        "consumable_id": info.consumable_id,

        # Joker 交易相關
        "joker_sold_id": info.joker_sold_id,
        "best_shop_joker_cost": info.best_shop_joker_cost,

        # v6.4: 手牌潛力指標
        "flush_potential": info.flush_potential,
        "straight_potential": info.straight_potential,
        "pairs_potential": info.pairs_potential,

        # v6.9: Joker 貢獻追蹤（用於高分獎勵計算）
        "joker_chip_contrib": info.joker_chip_contrib,
        "joker_mult_contrib": info.joker_mult_contrib,
        "joker_xmult_contrib": info.joker_xmult_contrib,
        "score_efficiency": info.score_efficiency,

        # v7.0: Boss Blind 識別
        "boss_blind_id": info.boss_blind_id,

        # v10.0: 商店品質評估
        "shop_quality_score": info.shop_quality_score,
        "reroll_count_this_shop": info.reroll_count_this_shop,

        # 0.3: 買到的商店格（0 = 沒買到、1 = Joker、2 = 消耗品、3 = 撲克牌）
        "shop_item_bought": info.shop_item_bought,
        "joker_bought_id": info.joker_bought_id,
    }
