"""Fused MaskablePPO trainer (CleanRL-style) for Joker Guide.

為什麼存在：SB3 MaskablePPO 在本專案每批 64 個環境的推論要 ~31 ms，其中絕大多數是 Python 開銷
（13 個 dict 觀測分別搬上 GPU、17 個動作頭各自建 Categorical 並逐頭套 mask）。本模組在數學上對齊
SB3 MaskablePPO（同一個 feature extractor、Tanh MLP、正交初始化、VecNormalize 式 reward 正規化、
clip / value clip / target_kl / GAE、所有動作頭 log-prob 相加），但：

* 觀測以單一扁平 tensor 上 GPU，在網路內切片
* 17 個動作頭以 (B, 17, 13) 的 padded tensor 一次完成 mask / 取樣 / log-prob / entropy
* Rollout buffer 常駐 GPU
* 時間截斷（MAX_STEPS）以 γ·V(s_terminal) bootstrap

用法：
    PYTHONPATH=python-env/src python -m joker_env.fast_ppo --n-envs 128 --timesteps 30000000 \
        --out runs/fast1
    PYTHONPATH=python-env/src python -m joker_env.fast_ppo --eval runs/fast1/ckpt_latest.pt --episodes 300
"""
from __future__ import annotations

import argparse
import math
import os
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from joker_env.client import JokerEnvClient
from joker_env.env import (
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_SELECT,
    ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_JOKER,
    ACTION_TYPE_USE_CONSUMABLE,
    BOSS_BLIND_COUNT,
    CARD_FEATURES,
    CONSUMABLE_FEATURES,
    CONSUMABLE_SLOT_COUNT,
    DECK_FEATURES,
    DECK_TYPE_FEATURES,
    HAND_SIZE,
    HAND_TYPE_COUNT,
    JOKER_ID_SIZE,
    JOKER_SINGLE_FEATURES,
    JOKER_SLOTS,
    SCALAR_COUNT,
    SELECTION_FEATURES,
    SHOP_JOKER_COUNT,
    SHOP_SINGLE_FEATURES,
    STAKE_FEATURES,
    TAG_FEATURES,
    TOTAL_OBS_SIZE,
    VOUCHER_FEATURES,
    _info_to_dict,
    apply_step_limit_truncation,
)
from joker_env.proto import joker_guide_pb2
from joker_env.reward import _STEP_INFO_FIELDS, RewardCalculator, step_info_from_fields

# ============================================================================
# 觀測切片（與 env._split_observation 相同的順序）
# ============================================================================
_SEGMENTS = [
    ("scalars", SCALAR_COUNT),
    ("selection", SELECTION_FEATURES),
    ("hand", HAND_SIZE * CARD_FEATURES),
    ("hand_type", HAND_TYPE_COUNT),
    ("deck", DECK_FEATURES),
    ("jokers", JOKER_SLOTS * JOKER_SINGLE_FEATURES),
    ("shop", SHOP_JOKER_COUNT * SHOP_SINGLE_FEATURES),
    ("boss", BOSS_BLIND_COUNT),
    ("deck_type", DECK_TYPE_FEATURES),
    ("stake", STAKE_FEATURES),
    ("vouchers", VOUCHER_FEATURES),
    ("consumables", CONSUMABLE_SLOT_COUNT * CONSUMABLE_FEATURES),
    ("tags", TAG_FEATURES),
]
SLICES: Dict[str, slice] = {}
_o = 0
for _name, _n in _SEGMENTS:
    SLICES[_name] = slice(_o, _o + _n)
    _o += _n
assert _o == TOTAL_OBS_SIZE, (_o, TOTAL_OBS_SIZE)

# ============================================================================
# 動作頭（MultiDiscrete）→ padded (17, 13) 索引
# ============================================================================
N_HEADS = len(ACTION_PARAM_SIZES)
MAX_HEAD = max(ACTION_PARAM_SIZES)
assert sum(ACTION_PARAM_SIZES) == ACTION_MASK_SIZE
_gather = np.full((N_HEADS, MAX_HEAD), ACTION_MASK_SIZE, dtype=np.int64)  # pad → 額外欄
_real = np.zeros((N_HEADS, MAX_HEAD), dtype=bool)
_o = 0
for _h, _n in enumerate(ACTION_PARAM_SIZES):
    _gather[_h, :_n] = np.arange(_o, _o + _n)
    _real[_h, :_n] = True
    _o += _n

# 每個頭由哪個 action_type 使用（-1 = 沒有 action_type 會讀它）
_HEAD_OWNER = np.full(N_HEADS, -1, dtype=np.int64)
_HEAD_OWNER[0] = -2  # action_type 頭永遠相關
_HEAD_OWNER[1 : 1 + HAND_SIZE] = ACTION_TYPE_SELECT
_HEAD_OWNER[1 + HAND_SIZE] = ACTION_TYPE_SELECT_BLIND
_HEAD_OWNER[2 + HAND_SIZE] = ACTION_TYPE_BUY_JOKER
_HEAD_OWNER[3 + HAND_SIZE] = ACTION_TYPE_SELL_JOKER
_HEAD_OWNER[6 + HAND_SIZE] = ACTION_TYPE_USE_CONSUMABLE
_HEAD_OWNER[8 + HAND_SIZE] = ACTION_TYPE_BUY_PACK


def collect_episodes(step_fn, obs, mask, episodes: int, n_envs: int) -> List[Dict[str, Any]]:
    """無偏的評估局收集：每個環境恰好貢獻 ceil(episodes / n_envs) 局。
    （「先完成的前 N 局」會偏向短局＝輸局；局數少時偏差很大）"""
    quota = -(-episodes // n_envs)
    per_env = [0] * n_envs
    res: List[Dict[str, Any]] = []
    while len(res) < quota * n_envs:
        obs, mask, finished = step_fn(obs, mask)
        for e in finished:
            k = e.get("env")
            if k is None:  # 舊後端沒有 env 編號：退回舊行為
                res.append(e)
            elif per_env[k] < quota:
                per_env[k] += 1
                res.append(e)
    return res


def engine_version() -> str:
    """遊戲規則版本（joker_core.ENGINE_VERSION）；寫進 checkpoint 與結果檔，不同版本的結果不可比較"""
    try:
        import joker_core

        return str(getattr(joker_core, "ENGINE_VERSION", "unknown"))
    except ImportError:
        return "unknown"


def entropy_coef(num_steps: int, start_steps: int, steps_this_run: int, ent_start: float, ent_final: float) -> float:
    """餘弦熵排程。與 HSM-16 相同的修正：進度用「絕對步數 / (續訓起點 + 本次步數)」，
    中斷後以剩餘步數續訓時排程接著走，而不是從 ent_start 重新開始。"""
    progress = min(1.0, num_steps / max(1, start_steps + steps_this_run))
    return ent_final + 0.5 * (ent_start - ent_final) * (1 + math.cos(math.pi * progress))


class MaskedMultiCategorical:
    """17 個 MultiDiscrete 頭一次完成的遮罩分佈（全被遮的頭 → 對真實選項均勻，與 SB3 相同）"""

    def __init__(self, lg: torch.Tensor, mask46: torch.Tensor, gather: torch.Tensor, real: torch.Tensor):
        """lg: (B, H, 13) 已 padding 的 logits（見 ActorCritic._trunk；或用 from_logits46 從 46 維轉換）"""
        b = lg.shape[0]
        pad_mask = torch.zeros((b, 1), device=mask46.device, dtype=torch.bool)
        mk = torch.cat([mask46, pad_mask], 1)[:, gather]
        none_legal = ~mk.any(-1, keepdim=True)
        # 全被遮的頭：取樣時對真實選項均勻；log-prob 與 entropy 記為 0（與 SB3 在 float32 下的實際行為一致，
        # 該頭不貢獻梯度）
        self.active = (~none_legal).squeeze(-1).float()  # (B, H)
        mk = torch.where(none_legal, real.unsqueeze(0).expand_as(mk), mk)
        lg = torch.where(none_legal, torch.zeros_like(lg), lg)
        self.logits = torch.where(mk, lg, torch.full_like(lg, -1e8))
        self.log_p = torch.log_softmax(self.logits, -1)

    @classmethod
    def from_logits46(cls, logits46: torch.Tensor, mask46: torch.Tensor, gather: torch.Tensor, real: torch.Tensor):
        pad = torch.zeros((logits46.shape[0], 1), device=logits46.device, dtype=logits46.dtype)
        return cls(torch.cat([logits46, pad], 1)[:, gather], mask46, gather, real)

    def sample(self) -> torch.Tensor:
        u = torch.rand_like(self.log_p).clamp_(1e-10, 1.0)
        return torch.argmax(self.log_p - torch.log(-torch.log(u)), -1)  # Gumbel-max

    def mode(self) -> torch.Tensor:
        return torch.argmax(self.log_p, -1)

    def log_prob_heads(self, actions: torch.Tensor) -> torch.Tensor:
        return self.log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1) * self.active  # (B, H)

    def entropy_heads(self) -> torch.Tensor:
        p = self.log_p.exp()
        return -(p * self.log_p).sum(-1) * self.active  # (B, H)


# ============================================================================
# 網路（等同 JokerFeaturesExtractor + SB3 MultiInputPolicy 預設結構）
# ============================================================================
class Encoder(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.joker_emb = nn.Embedding(JOKER_ID_SIZE + 1, embed_dim, padding_idx=0)
        self.shop_emb = nn.Embedding(JOKER_ID_SIZE + 1, embed_dim, padding_idx=0)
        self.cons_emb = nn.Embedding(CONSUMABLE_FEATURES + 1, embed_dim, padding_idx=0)
        self.out_dim = (
            SCALAR_COUNT + SELECTION_FEATURES + HAND_SIZE * CARD_FEATURES + HAND_TYPE_COUNT + DECK_FEATURES
            + JOKER_SLOTS * embed_dim + JOKER_SLOTS * 3 + SHOP_JOKER_COUNT * embed_dim + SHOP_JOKER_COUNT
            + BOSS_BLIND_COUNT + DECK_TYPE_FEATURES + STAKE_FEATURES + VOUCHER_FEATURES
            + CONSUMABLE_SLOT_COUNT * embed_dim + TAG_FEATURES
        )

    @staticmethod
    def _ids(onehot: torch.Tensor) -> torch.Tensor:
        has = onehot.sum(-1) > 0.5
        return (onehot.argmax(-1) + 1) * has.long()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        jokers = x[:, SLICES["jokers"]].view(b, JOKER_SLOTS, JOKER_SINGLE_FEATURES)
        shop = x[:, SLICES["shop"]].view(b, SHOP_JOKER_COUNT, SHOP_SINGLE_FEATURES)
        cons = x[:, SLICES["consumables"]].view(b, CONSUMABLE_SLOT_COUNT, CONSUMABLE_FEATURES)
        return torch.cat(
            [
                x[:, SLICES["scalars"]],
                x[:, SLICES["selection"]],
                x[:, SLICES["hand"]],
                x[:, SLICES["hand_type"]],
                x[:, SLICES["deck"]],
                self.joker_emb(self._ids(jokers[..., :JOKER_ID_SIZE])).flatten(1),
                jokers[..., JOKER_ID_SIZE : JOKER_ID_SIZE + 3].flatten(1),
                self.shop_emb(self._ids(shop[..., :JOKER_ID_SIZE])).flatten(1),
                shop[..., JOKER_ID_SIZE] / 10.0,
                x[:, SLICES["boss"]],
                x[:, SLICES["deck_type"]],
                x[:, SLICES["stake"]],
                x[:, SLICES["vouchers"]],
                self.cons_emb(self._ids(cons)).flatten(1),
                x[:, SLICES["tags"]],
            ],
            1,
        )


COMPACT_CARD = 6
_C_SEGMENTS = [
    ("scalars", SCALAR_COUNT), ("selection", SELECTION_FEATURES), ("hand", HAND_SIZE * COMPACT_CARD),
    ("hand_type", 1), ("deck", DECK_FEATURES), ("jokers", JOKER_SLOTS * 4), ("shop", SHOP_JOKER_COUNT * 2),
    ("boss", 1), ("deck_type", 1), ("stake", 1), ("vouchers", VOUCHER_FEATURES),
    ("consumables", CONSUMABLE_SLOT_COUNT), ("tags", TAG_FEATURES),
]
CSLICES: Dict[str, slice] = {}
_o = 0
for _name, _n in _C_SEGMENTS:
    CSLICES[_name] = slice(_o, _o + _n)
    _o += _n
COMPACT_RAW = _o
COMPACT_OBS_SIZE = (COMPACT_RAW + 7) // 8 * 8  # 與 Rust observation::COMPACT_OBS_SIZE 相同


class CompactEncoder(Encoder):
    """緊湊觀測（one-hot → ID，0 = 空）版本：輸出與 Encoder(完整觀測) 完全相同的特徵向量。
    one-hot 區段用 F.one_hot 在 GPU 上重建，ID 區段直接查 Embedding（不再 sum/argmax）。"""

    @staticmethod
    def _oh(ids: torch.Tensor, n: int) -> torch.Tensor:
        return nn.functional.one_hot(ids.long(), n + 1)[..., 1:].to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        hand = x[:, CSLICES["hand"]].view(b, HAND_SIZE, COMPACT_CARD)
        hand21 = torch.cat([self._oh(hand[..., 0], 13), self._oh(hand[..., 1], 4), hand[..., 2:6]], -1)
        jokers = x[:, CSLICES["jokers"]].view(b, JOKER_SLOTS, 4)
        shop = x[:, CSLICES["shop"]].view(b, SHOP_JOKER_COUNT, 2)
        cons = x[:, CSLICES["consumables"]]
        return torch.cat(
            [
                x[:, CSLICES["scalars"]],
                x[:, CSLICES["selection"]],
                hand21.flatten(1),
                self._oh(x[:, CSLICES["hand_type"]].squeeze(-1), HAND_TYPE_COUNT),
                x[:, CSLICES["deck"]],
                self.joker_emb(jokers[..., 0].long()).flatten(1),
                jokers[..., 1:4].flatten(1),
                self.shop_emb(shop[..., 0].long()).flatten(1),
                shop[..., 1] / 10.0,
                self._oh(x[:, CSLICES["boss"]].squeeze(-1), BOSS_BLIND_COUNT),
                self._oh(x[:, CSLICES["deck_type"]].squeeze(-1), DECK_TYPE_FEATURES),
                self._oh(x[:, CSLICES["stake"]].squeeze(-1), STAKE_FEATURES),
                x[:, CSLICES["vouchers"]],
                self.cons_emb(cons.long()).flatten(1),
                x[:, CSLICES["tags"]],
            ],
            1,
        )


def _mlp(inp: int, arch: List[int]) -> Tuple[nn.Sequential, int]:
    layers: List[nn.Module] = []
    for h in arch:
        lin = nn.Linear(inp, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        inp = h
    return nn.Sequential(*layers), inp


class ActorCritic(nn.Module):
    def __init__(self, net_arch: List[int], compact: bool = False):
        super().__init__()
        self.compact = compact
        self.obs_dim = COMPACT_OBS_SIZE if compact else TOTAL_OBS_SIZE
        self.encoder = CompactEncoder() if compact else Encoder()
        self.pi_net, d = _mlp(self.encoder.out_dim, net_arch)
        self.vf_net, d2 = _mlp(self.encoder.out_dim, net_arch)
        self.action_head = nn.Linear(d, ACTION_MASK_SIZE)
        self.value_head = nn.Linear(d2, 1)
        nn.init.orthogonal_(self.action_head.weight, 0.01)
        nn.init.zeros_(self.action_head.bias)
        nn.init.orthogonal_(self.value_head.weight, 1.0)
        nn.init.zeros_(self.value_head.bias)
        self.register_buffer("gather", torch.as_tensor(_gather))
        self.register_buffer("real", torch.as_tensor(_real))
        self.register_buffer("head_owner", torch.as_tensor(_HEAD_OWNER))

    amp: bool = False  # FP16 Tensor Core（只用於 MLP matmul；logits / mask / softmax / loss 維持 FP32）

    def _padded_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """把 46 維 action head 的「權重」gather 成 (H*13) 列：數學上等同先算 46 維 logits 再 gather，
        但 backward 變成對 (221×256) 權重的 index，而非對 (B×221) 活化值（profiler：IndexBackward 佔 10%）"""
        w = torch.cat([self.action_head.weight, self.action_head.weight.new_zeros(1, self.action_head.in_features)], 0)
        b = torch.cat([self.action_head.bias, self.action_head.bias.new_zeros(1)], 0)
        idx = self.gather.reshape(-1)
        return w[idx], b[idx]

    def _trunk(self, obs: torch.Tensor):
        f = self.encoder(obs)
        w, b = self._padded_head()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and obs.is_cuda):
            logits = nn.functional.linear(self.pi_net(f), w, b)
            value = self.value_head(self.vf_net(f))
        return logits.float().view(obs.shape[0], N_HEADS, MAX_HEAD), value.float().squeeze(-1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        logits, value = self._trunk(obs)
        return MaskedMultiCategorical(logits, mask, self.gather, self.real), value

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self._trunk(obs)[1]

    def head_weights(self, actions: torch.Tensor, relevant_only: bool) -> torch.Tensor:
        """(B, 17) 權重：預設全 1（與 SB3 相同）；relevant_only 時只計入被 action_type 使用的頭"""
        if not relevant_only:
            return torch.ones_like(actions, dtype=torch.float32)
        at = actions[:, :1]
        owner = self.head_owner.unsqueeze(0)
        return ((owner == -2) | (owner == at)).float()


# ============================================================================
# CUDA Graph：推論與 PPO 更新
# ============================================================================
class GraphedPolicy:
    """rollout 推論（固定 batch = n_envs）錄成 CUDA Graph：一次 replay 完成 encoder→MLP→遮罩→Gumbel-max 取樣"""

    def __init__(self, model: "ActorCritic", n: int, relevant: bool, dev: torch.device, compile_fn: bool = False):
        # compile_fn：用 Inductor 融合「encoder→MLP→遮罩 log-softmax」與「取樣後的 log-prob／動作打包」兩段確定性計算；
        # Gumbel 雜訊（torch.rand_like）留在 eager，讓 CUDA Graph 每次 replay 都推進 philox 狀態
        self._pre = self._pre_impl
        self._post = self._post_impl
        if compile_fn:
            self._pre = torch.compile(self._pre_impl, dynamic=False, mode="max-autotune-no-cudagraphs")
            self._post = torch.compile(self._post_impl, dynamic=False, mode="max-autotune-no-cudagraphs")
        self.obs = torch.zeros((n, model.obs_dim), device=dev)
        self.mask = torch.ones((n, ACTION_MASK_SIZE), dtype=torch.bool, device=dev)
        self.bits = torch.as_tensor(_BITS, device=dev)
        self.col_table = torch.as_tensor(_PARAM_COL, device=dev)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                self._body(model, relevant)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.act, self.logp, self.value, self.packed = self._body(model, relevant)

    @staticmethod
    def _pre_impl(model, obs, mask):
        dist, v = model(obs, mask)
        return dist.log_p, dist.active, v

    @staticmethod
    def _post_impl(model, log_p, active, u, relevant: bool, bits, col_table):
        act = torch.argmax(log_p - torch.log(-torch.log(u)), -1)  # Gumbel-max（與 MaskedMultiCategorical.sample 相同）
        w = model.head_weights(act, relevant)
        logp = (log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1) * active * w).sum(-1)
        packed = pack_actions_torch(act, bits, col_table)  # 動作打包也在 graph 內完成
        return act, logp, packed

    def _body(self, model, relevant):
        log_p, active, v = self._pre(model, self.obs, self.mask)
        u = torch.rand_like(log_p).clamp_(1e-10, 1.0)
        act, logp, packed = self._post(model, log_p, active, u, relevant, self.bits, self.col_table)
        return act, logp, v, packed

    def __call__(self, obs: torch.Tensor, mask: torch.Tensor):
        self.obs.copy_(obs, non_blocking=True)
        self.mask.copy_(mask, non_blocking=True)
        self.graph.replay()
        return self.act, self.logp, self.value


class GraphedUpdate:
    """PPO minibatch 更新：forward + loss + backward + grad clip 錄成一個 CUDA Graph，
    每個 minibatch 只同步一次（同時讀回 KL 與「梯度是否有限」），再呼叫一個 fused Adam kernel。

    語義與 eager 版本相同：approx_kl > 1.5·target_kl ⇒ 不做這次 optimizer step 並停止本輪更新（SB3）。
    FP16 時使用固定 loss scale，遇到 inf/nan 就跳過該步並把 scale 減半（取代 GradScaler 的同步點）。
    """

    def __init__(self, model, opt, bufs, a, dev, compile_loss: bool = False):
        self.model, self.opt, self.a = model, opt, a
        # Inductor 融合 loss 區塊（encoder→MLP→遮罩分佈→PPO loss）；profiler：elementwise 佔 GPU 時間 43.6%
        self._loss = (torch.compile(self._loss_impl, dynamic=False, mode="max-autotune-no-cudagraphs")
                      if compile_loss else self._loss_impl)
        self.f_obs, self.f_mask, self.f_act, self.f_logp, self.f_adv, self.f_ret, self.f_val = bufs
        self.idx = torch.zeros(a.batch_size, dtype=torch.long, device=dev)
        self.ent_coef = torch.zeros((), device=dev)
        self.inv_scale = torch.ones((), device=dev)
        # 動態 loss scale，語義與 torch.amp.GradScaler 預設相同（init 2^16、非有限 ×0.5、連續 2000 步有限 ×2），
        # 但不需要額外同步：判斷所需的「梯度是否有限」本來就隨 KL 一起讀回
        self.scale_value = (2.0 ** 16 if getattr(a, "dynamic_loss_scale", False) else 2.0 ** 12) if model.amp else 1.0
        self.inv_scale.fill_(1.0 / self.scale_value)
        self.dynamic = bool(model.amp and getattr(a, "dynamic_loss_scale", False))
        self.good_steps = 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        epoch_mode = isinstance(self, GraphedEpoch)
        with torch.cuda.stream(side):
            for _ in range(3):
                for p in self.params:
                    p.grad = None
                if epoch_mode:
                    self._warmup_grads()  # 不呼叫 optimizer.step，避免暖機時改到參數
                else:
                    self._body()
        torch.cuda.current_stream().wait_stream(side)
        if epoch_mode:
            # capturable fused Adam 需要先有 device 上的 state；用 found_inf=1 做一次「空」step 建立 state
            for p in self.params:
                p.grad = torch.zeros_like(p)
            self.skip.fill_(1.0)
            self.opt.step()
            self.skip.fill_(0.0)
        else:
            for p in self.params:
                p.grad = None
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._body()
        if epoch_mode:
            self.reset_stats()

    def _loss_impl(self, mb: torch.Tensor, ent_coef: torch.Tensor):
        a, m = self.a, self.model
        dist, v = m(self.f_obs[mb], self.f_mask[mb])
        act = self.f_act[mb]
        w = m.head_weights(act, a.relevant_heads)
        new_logp = (dist.log_prob_heads(act) * w).sum(-1)
        ent = (dist.entropy_heads() * w).sum(-1).mean()
        log_ratio = new_logp - self.f_logp[mb]
        ratio = log_ratio.exp()
        madv = self.f_adv[mb]
        if a.normalize_advantage:
            madv = (madv - madv.mean()) / (madv.std() + 1e-8)
        pg = torch.max(-madv * ratio, -madv * ratio.clamp(1 - a.clip_range, 1 + a.clip_range)).mean()
        old_v = self.f_val[mb]
        if a.clip_range_vf > 0:
            v = old_v + (v - old_v).clamp(-a.clip_range_vf, a.clip_range_vf)
        vf = ((self.f_ret[mb] - v) ** 2).mean()
        loss = pg + a.vf_coef * vf - ent_coef * ent
        kl = ((ratio.detach() - 1) - log_ratio.detach()).mean()
        clipfrac = ((ratio.detach() - 1).abs() > a.clip_range).float().mean()
        return loss, torch.stack([kl, pg.detach(), vf.detach(), ent.detach(), clipfrac])

    def _body(self) -> torch.Tensor:
        loss, st = self._loss(self.idx, self.ent_coef)
        (loss / self.inv_scale).backward()
        total_norm = self._unscale_and_clip()
        return torch.cat([st, torch.isfinite(total_norm).float().unsqueeze(0)])

    def _unscale_and_clip(self) -> torch.Tensor:
        """等同「grads *= inv_scale；clip_grad_norm_(max_grad_norm)」，但只掃過梯度一次（省一次完整的 grad 讀寫）。
        inv_scale 是 2 的冪次 ⇒ 在縮放後的梯度上算 norm 再乘 inv_scale、以及 g·(inv_scale·coef) 都與兩步版本逐位元相同。"""
        grads = [p.grad for p in self.params]
        total = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) * self.inv_scale
        coef = torch.clamp(self.a.max_grad_norm / (total + 1e-6), max=1.0)
        torch._foreach_mul_(grads, coef * self.inv_scale)
        return total

    def step(self, mb: torch.Tensor) -> Tuple[str, List[float]]:
        self.idx.copy_(mb)
        self.graph.replay()
        out = self.out.tolist()  # 每個 minibatch 唯一的同步點
        if self.a.target_kl > 0 and out[0] > 1.5 * self.a.target_kl:
            return "early", out
        if out[5] < 0.5:  # 梯度非有限：跳過這步並降低 loss scale（僅 FP16 會發生）
            self.scale_value = max(1.0, self.scale_value / 2) if not self.dynamic else self.scale_value / 2
            self.inv_scale.fill_(1.0 / self.scale_value)
            self.good_steps = 0
            return "skip", out
        self.opt.step()
        if self.dynamic:
            self.good_steps += 1
            if self.good_steps >= 2000:
                self.scale_value *= 2.0
                self.inv_scale.fill_(1.0 / self.scale_value)
                self.good_steps = 0
        return "ok", out


class GraphedEpoch(GraphedUpdate):
    """整個 epoch（所有 minibatch，含 optimizer step）錄成一個 CUDA Graph，每個 epoch 只同步一次。

    語義與逐 minibatch 版本（及 SB3）完全相同：
    - 某個 minibatch 的 approx_kl > 1.5·target_kl ⇒ GPU 端 stop_flag = 1；該 minibatch 與之後所有 minibatch
      的 optimizer step 都被跳過（fused Adam 讀 found_inf，跳過更新並回滾 step 計數），CPU 在 epoch 結束讀到
      stop_flag 後不再進行後續 epoch —— 等同 SB3「在 backward 前 break 並結束更新」。
    - 梯度非有限 ⇒ 只跳過該步並把 loss scale 減半（與 GraphedUpdate 相同）。
    需要 Adam(fused=True, capturable=True)。
    """

    def __init__(self, model, opt, bufs, a, dev, n_minibatches: int, compile_loss: bool = False):
        self.n_mb = n_minibatches
        if getattr(a, "dynamic_loss_scale", False):
            raise ValueError("--epoch-graph 目前只支援固定 loss scale（--no-dynamic-loss-scale）")
        if n_minibatches * a.batch_size != a.n_envs * a.n_steps:
            raise ValueError("--epoch-graph 需要 n_envs*n_steps 能被 batch_size 整除")
        self.perm = torch.zeros(n_minibatches * a.batch_size, dtype=torch.long, device=dev)
        self.stop = torch.zeros((), device=dev)
        self.skip = torch.zeros((), device=dev)
        self.acc = torch.zeros(5, device=dev)
        self.n_ok = torch.zeros((), device=dev)
        self.kl_limit = 1.5 * a.target_kl if a.target_kl > 0 else float("inf")
        opt.found_inf = self.skip  # fused Adam 讀這個 tensor：1 ⇒ 跳過更新、回滾 step
        super().__init__(model, opt, bufs, a, dev, compile_loss=compile_loss)

    def _minibatch(self, k: int) -> None:
        a = self.a
        # 複製到固定的 idx buffer：每個 minibatch 都用同一個 tensor，torch.compile 不會因 view offset 重新編譯
        self.idx.copy_(self.perm[k * a.batch_size : (k + 1) * a.batch_size])
        loss, st = self._loss(self.idx, self.ent_coef)
        torch._foreach_zero_([p.grad for p in self.params])
        (loss / self.inv_scale).backward()
        total_norm = self._unscale_and_clip()
        nonfinite = (~torch.isfinite(total_norm)).float()
        self.stop.copy_(torch.maximum(self.stop, (st[0] > self.kl_limit).float()))
        self.skip.copy_(torch.maximum(self.stop, nonfinite))
        self.opt.step()
        ok = 1.0 - self.skip
        self.acc.add_(st * ok)
        self.n_ok.add_(ok)
        # 非有限（且未停止）⇒ loss scale 減半 ⇔ inv_scale 加倍（上限 1）
        self.inv_scale.copy_(torch.clamp(self.inv_scale * (1.0 + nonfinite * (1.0 - self.stop)), max=1.0))

    def _body(self) -> torch.Tensor:  # 覆寫：一次錄完整個 epoch
        for k in range(self.n_mb):
            self._minibatch(k)
        return self.acc

    def _warmup_grads(self) -> None:
        # 建立 .grad（之後在 graph 內只做 zero_ + 累加），不做 optimizer step
        loss, _ = self._loss(self.perm[: self.a.batch_size], self.ent_coef)
        loss.backward()

    def run_epoch(self, perm: torch.Tensor) -> Tuple[bool, List[float], float]:
        self.perm.copy_(perm)
        self.graph.replay()
        vals = torch.cat([self.acc, self.n_ok.unsqueeze(0), self.stop.unsqueeze(0)]).tolist()  # 每個 epoch 唯一同步
        return vals[6] > 0.5, vals[:5], vals[5]

    def reset_stats(self) -> None:
        self.acc.zero_()
        self.n_ok.zero_()
        self.stop.zero_()


# ============================================================================
# 扁平批次環境（gRPC StepBatch；之後由 PyO3 版本替換）
# ============================================================================
_BITS = (1 << np.arange(HAND_SIZE)).astype(np.int64)
_OFF_BLIND = 1 + HAND_SIZE
_PARAM_FOR_TYPE = {
    ACTION_TYPE_SELECT_BLIND: _OFF_BLIND,
    ACTION_TYPE_BUY_JOKER: _OFF_BLIND + 1,
    ACTION_TYPE_SELL_JOKER: _OFF_BLIND + 2,
    ACTION_TYPE_USE_CONSUMABLE: _OFF_BLIND + 5,
    ACTION_TYPE_BUY_PACK: _OFF_BLIND + 7,
}


def actions_to_type_id(actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """向量化的 env._parse_action"""
    at = actions[:, 0].astype(np.int64)
    aid = np.zeros(len(actions), dtype=np.int64)
    sel = at == ACTION_TYPE_SELECT
    aid[sel] = (actions[sel, 1 : 1 + HAND_SIZE] * _BITS).sum(1)
    for t, col in _PARAM_FOR_TYPE.items():
        m = at == t
        aid[m] = actions[m, col]
    return at, aid


_PARAM_COL = np.zeros(13, dtype=np.int64)  # action_type → 參數所在欄（0 = 無參數）
for _t, _c in _PARAM_FOR_TYPE.items():
    _PARAM_COL[_t] = _c


def pack_actions_torch(act: torch.Tensor, bits: Optional[torch.Tensor] = None,
                       col_table: Optional[torch.Tensor] = None) -> torch.Tensor:
    """GPU 版 actions_to_type_id：(B, 17) → (B, 2) = (action_type, action_id)，只需把 2 欄搬回 CPU。
    bits / col_table 可預先放在 GPU（CUDA Graph 內不能做 host→device 拷貝）"""
    at = act[:, 0]
    if bits is None:
        bits = torch.as_tensor(_BITS, device=act.device)
    if col_table is None:
        col_table = torch.as_tensor(_PARAM_COL, device=act.device)
    cards = (act[:, 1 : 1 + HAND_SIZE] * bits).sum(1)
    col = col_table[at]
    param = act.gather(1, col.unsqueeze(1)).squeeze(1) * (col > 0)
    aid = torch.where(at == ACTION_TYPE_SELECT, cards, param)
    return torch.stack([at, aid], 1)


class FlatBatchEnv:
    def __init__(self, address: str, n_envs: int, seed: Optional[int] = None):
        self.n = n_envs
        self.client = JokerEnvClient(address)
        self.sids = [0] * n_envs
        self.rng = np.random.default_rng(seed) if seed else None
        self.calcs = [RewardCalculator() for _ in range(n_envs)]
        self.obs = np.zeros((n_envs, TOTAL_OBS_SIZE), dtype=np.float32)
        self.mask = np.zeros((n_envs, ACTION_MASK_SIZE), dtype=bool)
        self.ep_ret = np.zeros(n_envs)
        self.ep_len = np.zeros(n_envs, dtype=np.int64)

    def _seed(self) -> int:
        return int(self.rng.integers(1, (1 << 62))) if self.rng is not None else 0

    def _load(self, i: int, observation) -> None:
        self.obs[i] = np.asarray(observation.features.data, dtype=np.float32)
        m = np.asarray(observation.action_mask.data, dtype=np.float32)
        self.mask[i] = m[:ACTION_MASK_SIZE] > 0.5

    def _reset_one(self, i: int) -> None:
        r = self.client.reset_with_session(self.sids[i], seed=self._seed())
        self.sids[i] = r.session_id
        self._load(i, r.observation)
        self.calcs[i].reset()
        self.ep_ret[i] = 0.0
        self.ep_len[i] = 0

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for i in range(self.n):
            self._reset_one(i)
        return self.obs, self.mask

    def step(self, actions: np.ndarray):
        at, aid = actions_to_type_id(actions)
        reqs = [
            joker_guide_pb2.StepRequest(
                action=joker_guide_pb2.Action(action_type=int(at[i]), action_id=int(aid[i]), params=[]),
                session_id=self.sids[i],
            )
            for i in range(self.n)
        ]
        resp = self.client.step_batch(reqs).responses
        rewards = np.zeros(self.n, dtype=np.float32)
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.zeros(self.n, dtype=bool)
        finished: List[Dict[str, Any]] = []
        terminal_obs: Dict[int, np.ndarray] = {}
        for i, r in enumerate(resp):
            info = _info_to_dict(r.info)
            done = bool(r.done)
            trunc = apply_step_limit_truncation(info, done)
            rewards[i] = self.calcs[i].calculate(info)
            self.ep_ret[i] += rewards[i]
            self.ep_len[i] += 1
            self._load(i, r.observation)
            if done:
                terminated[i] = not trunc
                truncated[i] = trunc
                if trunc:
                    terminal_obs[i] = self.obs[i].copy()
                finished.append({"ret": float(self.ep_ret[i]), "len": int(self.ep_len[i]), "ante": info["ante"],
                                 "win": info["game_end"] == 1, "truncated": trunc})
                self._reset_one(i)
        return self.obs, self.mask, rewards, terminated, truncated, finished, terminal_obs


class CoreBatchEnv:
    """PyO3 同行程批次環境（joker_core.BatchEnv），介面與 FlatBatchEnv 相同；獎勵仍在 Python 計算"""

    def __init__(self, n_envs: int, seed: Optional[int] = None, deck: str = "standard", stake: str = "white"):
        import joker_core

        assert joker_core.OBS_SIZE == TOTAL_OBS_SIZE, (joker_core.OBS_SIZE, TOTAL_OBS_SIZE)
        self.n = n_envs
        self.core = joker_core.BatchEnv(n_envs, seed=seed, deck=deck, stake=stake)
        self.int_fields = list(joker_core.INT_FIELDS)
        self.float_fields = list(joker_core.FLOAT_FIELDS)
        missing = set(_STEP_INFO_FIELDS) - set(self.int_fields) - set(self.float_fields)
        assert not missing, f"joker_core info lacks StepInfo fields: {missing}"
        self.calcs = [RewardCalculator() for _ in range(n_envs)]
        self.ep_ret = np.zeros(n_envs)
        self.ep_len = np.zeros(n_envs, dtype=np.int64)

    def _infos(self, ints: np.ndarray, floats: np.ndarray) -> List[Dict[str, Any]]:
        fi, ff = self.int_fields, self.float_fields
        out = []
        for ir, fr in zip(ints.tolist(), floats.tolist()):
            d = dict(zip(fi, ir))
            d.update(zip(ff, fr))
            d["blind_cleared"] = bool(d["blind_cleared"])
            d["reroll_count_this_shop"] = int(d["reroll_count_this_shop"])
            out.append(d)
        return out

    def reset(self, seeds: Optional[List[int]] = None):
        obs, mask, _, _ = self.core.reset(seeds)
        for c in self.calcs:
            c.reset()
        self.ep_ret[:] = 0
        self.ep_len[:] = 0
        return obs, mask

    def step(self, actions: np.ndarray):
        at, aid = actions_to_type_id(actions)
        return self.step_raw(at, aid)

    def step_raw(self, at: np.ndarray, aid: np.ndarray):
        obs, mask, ints, floats, done, term = self.core.step(at.astype(np.int64), aid.astype(np.int64))
        infos = self._infos(ints, floats)
        rewards = np.zeros(self.n, dtype=np.float32)
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.zeros(self.n, dtype=bool)
        finished: List[Dict[str, Any]] = []
        terminal_obs: Dict[int, np.ndarray] = {}
        k = 0
        for i, info in enumerate(infos):
            d = bool(done[i])
            trunc = apply_step_limit_truncation(info, d)
            rewards[i] = self.calcs[i].calculate_info(step_info_from_fields(info))
            self.ep_ret[i] += rewards[i]
            self.ep_len[i] += 1
            if d:
                terminated[i] = not trunc
                truncated[i] = trunc
                if trunc:
                    terminal_obs[i] = term[k]
                k += 1
                finished.append({"ret": float(self.ep_ret[i]), "len": int(self.ep_len[i]), "ante": info["ante"],
                                 "win": info["game_end"] == 1, "truncated": trunc})
                self.calcs[i].reset()
                self.ep_ret[i] = 0.0
                self.ep_len[i] = 0
        self.last_infos = infos
        return obs, mask, rewards, terminated, truncated, finished, terminal_obs


class RustBatchEnv:
    """PyO3 + Rust 獎勵：rollout 熱路徑中沒有任何逐環境 Python 程式碼。
    獎勵與 reward.py 逐位元相同（tests/test_reward_rust_parity.py）。

    zero_copy=True：Rust 直接寫入預先配置的 PyTorch pinned memory（step_fast_into），
    呼叫端用 .to(dev, non_blocking=True) 非同步搬上 GPU。下一次寫入同一塊 pinned buffer 之前，
    rollout 必然已對同一個 CUDA stream 做過 act.cpu() 同步，因此不會覆寫尚未搬完的資料。"""

    def __init__(self, n_envs: int, seed: Optional[int] = None, compact: bool = False, zero_copy: bool = False,
                 reward_config: Optional[str] = None, deck: str = "standard", stake: str = "white"):
        import joker_core

        self.n = n_envs
        self.core = joker_core.BatchEnv(n_envs, seed=seed, compact=compact, reward_config=reward_config,
                                        deck=deck, stake=stake)
        self.width = self.core.obs_width
        assert self.width == (COMPACT_OBS_SIZE if compact else TOTAL_OBS_SIZE)
        self.zero_copy = zero_copy
        if zero_copy:
            pin = torch.cuda.is_available()
            self.obs_buf = torch.empty((n_envs, self.width), dtype=torch.float32, pin_memory=pin)
            self.mask_buf = torch.empty((n_envs, ACTION_MASK_SIZE), dtype=torch.bool, pin_memory=pin)
            self.rew = np.zeros(n_envs, dtype=np.float32)
            self.term = np.zeros(n_envs, dtype=bool)
            self.trunc = np.zeros(n_envs, dtype=bool)

    def reset(self, seeds: Optional[List[int]] = None):
        obs, mask, _, _ = self.core.reset(seeds)
        if self.zero_copy:
            self.obs_buf.numpy()[:] = obs
            self.mask_buf.numpy()[:] = mask
            return self.obs_buf, self.mask_buf
        return obs, mask

    def step(self, actions: np.ndarray):
        at, aid = actions_to_type_id(actions)
        return self.step_packed(at, aid)

    def step_packed(self, at: np.ndarray, aid: np.ndarray):
        at = np.ascontiguousarray(at, dtype=np.int64)
        aid = np.ascontiguousarray(aid, dtype=np.int64)
        if self.zero_copy:
            term_obs, fin = self.core.step_fast_into(
                at, aid, self.obs_buf.numpy(), self.mask_buf.numpy(), self.rew, self.term, self.trunc
            )
            obs, mask, rew, term, trunc = self.obs_buf, self.mask_buf, self.rew.copy(), self.term.copy(), self.trunc.copy()
        else:
            obs, mask, rew, term, trunc, term_obs, fin = self.core.step_fast(at, aid)
        terminal_obs: Dict[int, np.ndarray] = {}
        done_idx = np.flatnonzero(term | trunc)
        if trunc.any():
            for k, i in enumerate(done_idx):
                if trunc[i]:
                    terminal_obs[int(i)] = term_obs[k]
        finished = [
            {"ret": float(f[0]), "len": int(f[1]), "ante": int(f[2]), "win": bool(f[3]), "truncated": bool(trunc[i]),
             "env": int(i)}
            for f, i in zip(fin, done_idx)
        ]
        return obs, mask, rew, term, trunc, finished, terminal_obs


def to_device(x, dev: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dev, non_blocking=True)
    return torch.as_tensor(x, device=dev)


def make_env(backend: str, port: int, n_envs: int, seed: Optional[int], compact: bool = False, zero_copy: bool = False,
             reward_config: Optional[str] = None, deck: str = "standard", stake: str = "white"):
    """reward_config：JSON 文字（configs/reward/*.json）。Rust 獎勵直接收；Python 獎勵（pyo3-pyreward / grpc）
    經由 JOKER_REWARD_CONFIG 環境變數讀同一份檔案（train() 會設定）"""
    if backend == "auto":
        try:
            import joker_core  # noqa: F401

            backend = "pyo3"
        except ImportError:
            backend = "grpc"
    print(f"env backend: {backend}", flush=True)
    if backend == "pyo3":
        return RustBatchEnv(n_envs, seed=seed, compact=compact, zero_copy=zero_copy, reward_config=reward_config,
                            deck=deck, stake=stake)
    if backend == "pyo3-pyreward":
        return CoreBatchEnv(n_envs, seed=seed, deck=deck, stake=stake)
    assert (deck, stake) == ("standard", "white"), "gRPC 後端只支援預設牌組與難度（--deck/--stake 需要 pyo3 後端）"
    return FlatBatchEnv(f"127.0.0.1:{port}", n_envs, seed=seed)


# ============================================================================
# Reward 正規化（等同 VecNormalize(norm_obs=False, norm_reward=True)）
# ============================================================================
class RewardNormalizer:
    def __init__(self, n: int, gamma: float, clip: float = 10.0, eps: float = 1e-8):
        self.gamma, self.clip, self.eps = gamma, clip, eps
        self.ret = np.zeros(n)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def _update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(), x.var(), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, r: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + r
        self._update(self.ret)
        out = np.clip(r / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        self.ret[dones] = 0.0
        return out.astype(np.float32)

    def state_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: Dict[str, float]) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


# ============================================================================
# 訓練
# ============================================================================
def train(a: argparse.Namespace) -> None:
    a.deck = a.deck or "standard"  # 存進 checkpoint（vars(a)），評估時沿用
    a.stake = a.stake or "white"
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zc = bool(a.zero_copy and dev.type == "cuda")
    reward_text = None
    if a.reward_config:
        reward_text = Path(a.reward_config).read_text()
        from joker_env.reward import RewardConfig

        print(f"reward config {a.reward_config}: {RewardConfig.from_json(reward_text)}", flush=True)  # 兩邊都先驗證一次
        os.environ["JOKER_REWARD_CONFIG"] = str(Path(a.reward_config).resolve())  # Python 獎勵路徑
    if a.compact_obs:
        assert a.backend in ("pyo3", "auto"), "--compact-obs 需要 pyo3 後端"
    if a.double_buffer:
        assert a.n_envs % 2 == 0
        half = a.n_envs // 2
        env_halves = [RustBatchEnv(half, seed=(a.seed * 2 + k) if a.seed else None, compact=a.compact_obs, zero_copy=zc,
                                   reward_config=reward_text, deck=a.deck, stake=a.stake)
                      for k in range(2)]
        env = None
    else:
        env = make_env("pyo3" if a.compact_obs else a.backend, a.port, a.n_envs, a.seed, compact=a.compact_obs, zero_copy=zc,
                       reward_config=reward_text, deck=a.deck, stake=a.stake)
    model = ActorCritic(a.net_arch, compact=a.compact_obs).to(dev)
    model.amp = bool(a.amp and dev.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate, eps=1e-5, fused=dev.type == "cuda",
                           capturable=bool(a.epoch_graph and dev.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp)
    rnorm = RewardNormalizer(a.n_envs, a.gamma)
    num_steps = 0
    ckpt_path = Path(a.resume) if a.resume else (out_dir / "ckpt_latest.pt")
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        rnorm.load_state_dict(ck["reward_norm"])
        num_steps = ck["num_timesteps"]
        print(f"resumed from {ckpt_path} at {num_steps:,} steps")
    start_steps = num_steps
    policy_step = torch.compile(model) if a.compile else model
    use_graph = a.cuda_graph and dev.type == "cuda"

    writer = None
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out_dir / "tb"))

    T, N = a.n_steps, a.n_envs
    obs_b = torch.zeros((T, N, model.obs_dim), device=dev)
    mask_b = torch.zeros((T, N, ACTION_MASK_SIZE), dtype=torch.bool, device=dev)
    act_b = torch.zeros((T, N, N_HEADS), dtype=torch.long, device=dev)
    logp_b = torch.zeros((T, N), device=dev)
    val_b = torch.zeros((T, N), device=dev)
    rew_b = torch.zeros((T, N), device=dev)
    done_b = torch.zeros((T, N), device=dev)

    f_views = (obs_b.view(T * N, -1), mask_b.view(T * N, -1), act_b.view(T * N, -1), logp_b.view(T * N),
               None, None, val_b.view(T * N))
    adv_store = torch.zeros((T * N,), device=dev)
    ret_store = torch.zeros((T * N,), device=dev)
    gpolicy = (GraphedPolicy(model, N // 2 if a.double_buffer else N, a.relevant_heads, dev, compile_fn=a.compile_policy)
               if use_graph else None)
    def gae(last_obs: torch.Tensor, last_done: torch.Tensor):
        with torch.no_grad():
            next_v = model.value(last_obs)
            adv = torch.zeros_like(rew_b)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nonterm = 1.0 - (last_done if t == T - 1 else done_b[t + 1])
                nv = next_v if t == T - 1 else val_b[t + 1]
                delta = rew_b[t] + a.gamma * nv * nonterm - val_b[t]
                last = delta + a.gamma * a.gae_lambda * nonterm * last
                adv[t] = last
            return adv, adv + val_b

    class GraphedGAE:
        """GAE（含 bootstrap 的 value forward）錄成一個 CUDA Graph：同樣的 kernel、同樣的順序，結果與 eager 逐位元相同"""

        def __init__(self):
            self.obs = torch.zeros((N, model.obs_dim), device=dev)
            self.done = torch.zeros(N, device=dev)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    gae(self.obs, self.done)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = gae(self.obs, self.done)

        def __call__(self, last_obs: torch.Tensor, last_done: torch.Tensor):
            self.obs.copy_(last_obs)
            self.done.copy_(last_done)
            self.graph.replay()
            return self.out

    ggae = GraphedGAE() if use_graph else None
    ggae_checked = False
    gupdate = None
    if use_graph:
        assert (T * N) % a.batch_size == 0, "CUDA graph 需要 n_steps*n_envs 為 batch_size 的倍數"
        bufs_ = (f_views[0], f_views[1], f_views[2], f_views[3], adv_store, ret_store, f_views[6])
        if a.epoch_graph:
            gupdate = GraphedEpoch(model, opt, bufs_, a, dev, n_minibatches=(T * N) // a.batch_size,
                                   compile_loss=a.compile_update)
        else:
            gupdate = GraphedUpdate(model, opt, bufs_, a, dev, compile_loss=a.compile_update)

    if a.double_buffer:
        halves_state = []
        for e in env_halves:
            o_, m_ = e.reset()
            halves_state.append([to_device(o_, dev), to_device(m_, dev)])
        obs = torch.cat([h[0] for h in halves_state])
        mask = torch.cat([h[1] for h in halves_state])
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=1)
    else:
        obs_np, mask_np = env.reset()
        obs = to_device(obs_np, dev)
        mask = to_device(mask_np, dev)
    next_done = torch.zeros(N, device=dev)
    recent: deque = deque(maxlen=200)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))

    def save(tag: str) -> None:
        ck = {"model": model.state_dict(), "optim": opt.state_dict(), "reward_norm": rnorm.state_dict(),
              "num_timesteps": num_steps, "args": vars(a),
              "reward_config": reward_text, "engine_version": engine_version()}
        tmp = out_dir / "ckpt_tmp.pt"
        torch.save(ck, tmp)
        os.replace(tmp, out_dir / "ckpt_latest.pt")
        if tag:
            torch.save(ck, out_dir / f"ckpt_{tag}.pt")

    def policy_half(o: torch.Tensor, m: torch.Tensor):
        if use_graph:
            act_, lp_, v_ = gpolicy(o, m)
            return act_.clone(), lp_.clone(), v_.clone(), gpolicy.packed.clone()
        with torch.no_grad():
            dist_, v_ = policy_step(o, m)
            act_ = dist_.sample()
            w_ = model.head_weights(act_, a.relevant_heads)
            return act_, (dist_.log_prob_heads(act_) * w_).sum(-1), v_, pack_actions_torch(act_)

    prof = {"infer": 0.0, "handle": 0.0}

    def rollout_double(t_steps: int) -> float:
        """軟體管線：GPU 推論一半環境的同時，Rust（釋放 GIL）步進另一半；演算法與單緩衝完全相同"""
        nonlocal obs, mask, next_done
        H = N // 2
        sl = [slice(0, H), slice(H, N)]
        waited = 0.0
        acts: List[Any] = [None, None]

        def infer(k: int, t: int):
            ti = time.time()
            try:
                return _infer(k, t)
            finally:
                prof["infer"] += time.time() - ti

        def _infer(k: int, t: int):
            o, m = halves_state[k]
            obs_b[t, sl[k]] = o
            mask_b[t, sl[k]] = m
            done_b[t, sl[k]] = next_done[sl[k]]
            act_, lp_, v_, packed_ = policy_half(o, m)
            act_b[t, sl[k]] = act_
            logp_b[t, sl[k]] = lp_
            val_b[t, sl[k]] = v_
            return packed_.cpu().numpy()  # (H, 2)：唯一必要的 D2H

        def handle(k: int, res, rew_full, dones_full):
            th = time.time()
            try:
                return _handle(k, res, rew_full, dones_full)
            finally:
                prof["handle"] += time.time() - th

        def _handle(k: int, res, rew_full, dones_full):
            o_, m_, r_, term_, trunc_, finished_, term_obs_ = res
            halves_state[k] = [to_device(o_, dev), to_device(m_, dev)]
            rew_full[sl[k]] = r_
            dones_full[sl[k]] = term_ | trunc_
            recent.extend(finished_)
            return {i_ + sl[k].start: v for i_, v in term_obs_.items()}

        acts[0] = infer(0, 0)
        fut_a = pool.submit(env_halves[0].step_packed, acts[0][:, 0], acts[0][:, 1])
        for t in range(t_steps):
            rew_full = np.zeros(N, dtype=np.float32)
            dones_full = np.zeros(N, dtype=bool)
            acts[1] = infer(1, t)                      # GPU：B 半邊（與 A 半邊的 Rust 步進重疊）
            tw = time.time()
            res_a = fut_a.result()
            waited += time.time() - tw
            fut_b = pool.submit(env_halves[1].step_packed, acts[1][:, 0], acts[1][:, 1])
            term_obs_all = handle(0, res_a, rew_full, dones_full)
            if t + 1 < t_steps:
                acts[0] = infer(0, t + 1)              # GPU：A 半邊下一步（與 B 半邊的 Rust 步進重疊）
            tw = time.time()
            res_b = fut_b.result()
            waited += time.time() - tw
            term_obs_all.update(handle(1, res_b, rew_full, dones_full))
            if t + 1 < t_steps:
                fut_a = pool.submit(env_halves[0].step_packed, acts[0][:, 0], acts[0][:, 1])
            rn = rnorm(rew_full, dones_full)           # 整個 N 一次正規化（與單緩衝相同的統計順序）
            if term_obs_all:
                idx = list(term_obs_all)
                with torch.no_grad():
                    tv = model.value(torch.as_tensor(np.stack([term_obs_all[i_] for i_ in idx]), device=dev)).cpu().numpy()
                rn[idx] += a.gamma * tv
            rew_b[t] = torch.as_tensor(rn, device=dev)
            next_done = torch.as_tensor(dones_full.astype(np.float32), device=dev)
        obs = torch.cat([h[0] for h in halves_state])
        mask = torch.cat([h[1] for h in halves_state])
        return waited

    next_save = (num_steps // a.save_interval + 1) * a.save_interval
    t_start = time.time()
    total = a.timesteps
    it = 0
    while num_steps - start_steps < total and not stop["flag"]:
        it += 1
        ent_coef = entropy_coef(num_steps, start_steps, total, a.ent_coef, a.ent_final)
        t0 = time.time()
        env_time = 0.0
        prof["infer"] = prof["handle"] = 0.0
        # -------------------------------------------------------- rollout
        if a.double_buffer:
            env_time += rollout_double(t_steps=T)
        else:
            for t in range(T):
                obs_b[t] = obs
                mask_b[t] = mask
                done_b[t] = next_done
                if use_graph:
                    act, lp, v = gpolicy(obs, mask)
                    logp_b[t] = lp
                else:
                    with torch.no_grad():
                        dist, v = policy_step(obs, mask)
                        act = dist.sample()
                        w = model.head_weights(act, a.relevant_heads)
                        logp_b[t] = (dist.log_prob_heads(act) * w).sum(-1)
                val_b[t] = v
                act_b[t] = act
                te = time.time()
                o, m, r, term, trunc, finished, term_obs = env.step(act.cpu().numpy())
                env_time += time.time() - te
                dones = term | trunc
                rn = rnorm(r, dones)
                if term_obs:
                    idx = list(term_obs)
                    with torch.no_grad():
                        tv = model.value(torch.as_tensor(np.stack([term_obs[i] for i in idx]), device=dev)).cpu().numpy()
                    rn[idx] += a.gamma * tv
                rew_b[t] = torch.as_tensor(rn, device=dev)
                next_done = torch.as_tensor(dones.astype(np.float32), device=dev)
                obs = to_device(o, dev)
                mask = to_device(m, dev)
                recent.extend(finished)
        num_steps += T * N
        t1 = time.time()
        # -------------------------------------------------------- GAE
        if ggae is not None:
            adv, ret = ggae(obs, next_done)
            if not ggae_checked:  # 第一輪自我檢查：graph 版 GAE 與 eager 逐位元相同
                adv_e, ret_e = gae(obs, next_done)
                assert torch.equal(adv, adv_e) and torch.equal(ret, ret_e), "graphed GAE != eager GAE"
                ggae_checked = True
        else:
            adv, ret = gae(obs, next_done)
        if a.timing:
            torch.cuda.synchronize()
        t_gae = time.time()
        # -------------------------------------------------------- update
        B = T * N
        f_obs, f_mask, f_act = obs_b.view(B, -1), mask_b.view(B, -1), act_b.view(B, -1)
        f_logp, f_adv, f_ret, f_val = logp_b.view(B), adv.view(B), ret.view(B), val_b.view(B)
        def eager_update():
            nonlocal_early = [False]
            acc = torch.zeros(5, device=dev)  # pg, vf, ent, kl, clipfrac（留在 GPU，epoch 結束才同步）
            n_mb = 0
            for _epoch in range(a.n_epochs):
                perm = torch.randperm(B, device=dev)
                for s in range(0, B, a.batch_size):
                    mb = perm[s : s + a.batch_size]
                    dist, v = model(f_obs[mb], f_mask[mb])
                    w = model.head_weights(f_act[mb], a.relevant_heads)
                    new_logp = (dist.log_prob_heads(f_act[mb]) * w).sum(-1)
                    ent = (dist.entropy_heads() * w).sum(-1).mean()
                    log_ratio = new_logp - f_logp[mb]
                    ratio = log_ratio.exp()
                    madv = f_adv[mb]
                    if a.normalize_advantage and len(mb) > 1:
                        madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                    pg = torch.max(-madv * ratio, -madv * ratio.clamp(1 - a.clip_range, 1 + a.clip_range)).mean()
                    if a.clip_range_vf > 0:
                        v = f_val[mb] + (v - f_val[mb]).clamp(-a.clip_range_vf, a.clip_range_vf)
                    vf = ((f_ret[mb] - v) ** 2).mean()
                    loss = pg + a.vf_coef * vf - ent_coef * ent
                    kl_t = ((ratio.detach() - 1) - log_ratio.detach()).mean()
                    # SB3 語義：approx_kl > 1.5·target_kl 時，在 backward 之前停止
                    if a.target_kl > 0 and (a.kl_check_every <= 1 or n_mb % a.kl_check_every == 0):
                        if kl_t.item() > 1.5 * a.target_kl:
                            nonlocal_early[0] = True
                            break
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
                    scaler.step(opt)
                    scaler.update()
                    acc += torch.stack([pg.detach(), vf.detach(), ent.detach(), kl_t,
                                        ((ratio.detach() - 1).abs() > a.clip_range).float().mean()])
                    n_mb += 1
                if nonlocal_early[0]:
                    break
            accv = (acc / max(1, n_mb)).tolist()
            stats = {"pg": accv[0], "vf": accv[1], "ent": accv[2], "kl": accv[3], "clipfrac": accv[4], "n": 1}
            stats["early"] = nonlocal_early[0]
            return stats

        if gupdate is not None:
            adv_store.copy_(f_adv)
            ret_store.copy_(f_ret)
            gupdate.ent_coef.fill_(ent_coef)
            sums = np.zeros(5)
            n_mb = 0
            early = False
            if isinstance(gupdate, GraphedEpoch):
                gupdate.reset_stats()
                vals, n_ok = [0.0] * 5, 0.0
                for _epoch in range(a.n_epochs):
                    stopped, vals, n_ok = gupdate.run_epoch(torch.randperm(B, device=dev))
                    if stopped:
                        early = True
                        break
                # acc 是 [kl, pg, vf, ent, clipfrac] 的累加
                sums = np.array([vals[1], vals[2], vals[3], vals[0], vals[4]])
                n_mb = int(round(n_ok))
            for _epoch in range(0 if isinstance(gupdate, GraphedEpoch) else a.n_epochs):
                perm = torch.randperm(B, device=dev)
                for s_ in range(0, B, a.batch_size):
                    status, mb_out = gupdate.step(perm[s_ : s_ + a.batch_size])
                    if status == "early":
                        early = True
                        break
                    if status == "ok":
                        sums += np.array([mb_out[1], mb_out[2], mb_out[3], mb_out[0], mb_out[4]])
                        n_mb += 1
                if early:
                    break
            accv = (sums / max(1, n_mb)).tolist()
            stats = {"pg": accv[0], "vf": accv[1], "ent": accv[2], "kl": accv[3], "clipfrac": accv[4], "n": 1}
        else:
            stats = eager_update()
            early = stats.pop("early")
        t2 = time.time()
        n = max(1, stats["n"])
        fps = int((num_steps - start_steps) / (time.time() - t_start))
        ante = np.mean([e["ante"] for e in recent]) if recent else 0.0
        win = np.mean([e["win"] for e in recent]) if recent else 0.0
        epret = np.mean([e["ret"] for e in recent]) if recent else 0.0
        print(
            f"it {it} | {num_steps:,} steps | FPS {fps:,} | rollout {1e3 * (t1 - t0):.1f}ms (env {1e3 * env_time:.1f}ms) "
            f"update {1e3 * (t2 - t1):.1f}ms{f' (gae {1e3 * (t_gae - t1):.1f}ms; rollout infer {1e3 * prof["infer"]:.1f}ms handle {1e3 * prof["handle"]:.1f}ms)' if a.timing else ''} | ante {ante:.2f} win {win:.3f} ret {epret:.2f} | "
            f"ent {stats['ent'] / n:.2f} kl {stats['kl'] / n:.4f}{' (early stop)' if early else ''}",
            flush=True,
        )
        if writer is not None:
            for k, v_ in {
                "time/fps": fps, "game/final_ante_mean": ante, "game/win_rate": win, "rollout/ep_rew_mean": epret,
                "train/policy_loss": stats["pg"] / n, "train/value_loss": stats["vf"] / n,
                "train/entropy": stats["ent"] / n, "train/approx_kl": stats["kl"] / n,
                "train/clip_fraction": stats["clipfrac"] / n, "train/ent_coef": ent_coef,
                "time/rollout_s": t1 - t0, "time/env_s": env_time, "time/update_s": t2 - t1,
            }.items():
                writer.add_scalar(k, v_, num_steps)
        if num_steps >= next_save:
            save(str(num_steps))
            next_save += a.save_interval
    save(str(num_steps))
    print(f"saved {out_dir / 'ckpt_latest.pt'} at {num_steps:,} steps", flush=True)


# ============================================================================
# 評估
# ============================================================================
def evaluate(a: argparse.Namespace) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.eval, map_location=dev, weights_only=False)
    compact = bool(ck["args"].get("compact_obs", False))
    model = ActorCritic(ck["args"]["net_arch"], compact=compact).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    deck = a.deck or ck["args"].get("deck") or "standard"  # 預設：用訓練時的牌組與難度
    stake = a.stake or ck["args"].get("stake") or "white"
    env = make_env("pyo3" if compact else a.backend, a.port, a.n_envs, a.seed or 12345, compact=compact,
                   deck=deck, stake=stake)
    obs, mask = env.reset()

    def step_fn(obs, mask):
        with torch.no_grad():
            dist, _ = model(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (dist.sample() if a.stochastic else dist.mode()).cpu().numpy()
        obs, mask, _, _, _, finished, _ = env.step(act)
        return obs, mask, finished

    results = collect_episodes(step_fn, obs, mask, a.episodes, a.n_envs)
    antes = [r["ante"] for r in results]
    summary = {
        "checkpoint": a.eval, "num_timesteps": ck["num_timesteps"], "deck": deck, "stake": stake, "episodes": len(results),
        "win_rate": float(np.mean([r["win"] for r in results])), "mean_ante": float(np.mean(antes)),
        "ante_hist": {int(k): int(v) for k, v in zip(*np.unique(antes, return_counts=True))},
        "mean_len": float(np.mean([r["len"] for r in results])),
        "step_limit_truncations": int(sum(r["truncated"] for r in results)),
    }
    print(summary, flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["auto", "pyo3", "pyo3-pyreward", "grpc"], default="auto",
                   help="環境後端：pyo3（同行程 + Rust 獎勵，最快）、pyo3-pyreward（同行程 + Python 獎勵）、grpc")
    p.add_argument("--rayon-threads", type=int, default=0, help="Rust 平行執行緒數（0 = rayon 預設）")
    p.add_argument("--torch-threads", type=int, default=1, help="PyTorch CPU 執行緒數（避免與 rayon 搶核心）")
    p.add_argument("--port", type=int, default=int(os.environ.get("JOKER_BASE_PORT", "50051")))
    p.add_argument("--out", default="runs/fast")
    p.add_argument("--resume", default=None)
    p.add_argument("--deck", default=None,
                   help="起始牌組名稱（standard、red、blue、...）；訓練預設 standard，評估預設沿用 checkpoint 的設定")
    p.add_argument("--stake", default=None,
                   help="難度名稱（white、red、green、black、blue、purple、orange、gold）；訓練預設 white")
    p.add_argument("--reward-config", default=None,
                   help="獎勵設定 JSON（configs/reward/*.json）；不給 = 預設（與舊版逐位元相同）")
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--n-epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--clip-range-vf", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.06)
    p.add_argument("--ent-final", type=float, default=0.025)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--normalize-advantage", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--net-arch", type=int, nargs="+", default=[512, 512, 256])
    p.add_argument("--relevant-heads", action="store_true",
                   help="只把被 action_type 使用的動作頭計入 log-prob/entropy（降低無關頭的梯度雜訊；預設關閉以對齊 SB3）")
    p.add_argument("--compile", action="store_true", help="torch.compile 推論路徑")
    p.add_argument("--compact-obs", action="store_true",
                   help="緊湊觀測（one-hot → ID，232 維，約為原本 1/7；GPU 端重建完全相同的特徵）")
    p.add_argument("--zero-copy", action="store_true",
                   help="Rust 直接寫入 pinned memory + 非同步 H2D（pyo3 後端）")
    p.add_argument("--double-buffer", action="store_true",
                   help="CPU/GPU 雙緩衝：兩半環境交錯，GPU 推論與 Rust 步進重疊（需要 pyo3 後端）")
    p.add_argument("--cuda-graph", action="store_true", help="推論與 PPO 更新錄成 CUDA Graph（需要 CUDA）")
    p.add_argument("--compile-policy", action="store_true",
                   help="用 Inductor 融合 rollout 推論的確定性部分（需 --cuda-graph；Gumbel 雜訊仍為 eager）")
    p.add_argument("--dynamic-loss-scale", action=argparse.BooleanOptionalAction, default=False,
                   help="FP16 動態 loss scale（GradScaler 語義：init 2^16、連續 2000 步有限就 ×2）")
    p.add_argument("--timing", action="store_true", help="在 GAE 後同步一次，log 中顯示 GAE 耗時（診斷用）")
    p.add_argument("--epoch-graph", action="store_true",
                   help="整個 epoch（含 optimizer step）錄成一個 CUDA Graph，每 epoch 只同步一次（需 --cuda-graph）")
    p.add_argument("--compile-update", action="store_true",
                   help="以 Inductor 融合更新的 loss 區塊（encoder→MLP→分佈→PPO loss），再錄進 CUDA Graph")
    p.add_argument("--amp", action="store_true", help="FP16 Tensor Core（僅 MLP matmul；logits/mask/loss 為 FP32）")
    p.add_argument("--kl-check-every", type=int, default=1,
                   help="每幾個 minibatch 做一次 target_kl 檢查（1 = 與 SB3 相同，每個都檢查，需一次 GPU 同步）")
    p.add_argument("--save-interval", type=int, default=1_048_576)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval", default=None, help="評估模式：checkpoint 路徑")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--stochastic", action="store_true")
    a = p.parse_args()
    if a.rayon_threads > 0:
        os.environ["RAYON_NUM_THREADS"] = str(a.rayon_threads)  # 必須在 joker_core 第一次使用 rayon 前設定
    torch.set_num_threads(a.torch_threads)
    if a.eval:
        evaluate(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
