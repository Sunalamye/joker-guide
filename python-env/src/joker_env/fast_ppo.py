"""Fused MaskablePPO trainer (CleanRL-style) for Joker Guide.

為什麼存在：SB3 MaskablePPO 在本專案每批 64 個環境的推論要 ~31 ms，其中絕大多數是 Python 開銷
（每組 dict 觀測分別搬上 GPU、每個動作頭各自建 Categorical 並逐頭套 mask）。本模組在數學上對齊
SB3 MaskablePPO（同一個 feature extractor、Tanh MLP、正交初始化、VecNormalize 式 reward 正規化、
clip / value clip / target_kl / GAE、所有動作頭 log-prob 相加），但：

* 觀測以單一扁平 tensor 上 GPU，在網路內切片
* 所有動作頭以 (B, 頭數, 最大頭寬) 的 padded tensor 一次完成 mask / 取樣 / log-prob / entropy
* Rollout buffer 常駐 GPU
* 時間截斷（MAX_STEPS）以 γ·V(s_terminal) bootstrap

用法：
    PYTHONPATH=python-env/src python -m joker_env.fast_ppo --n-envs 128 --timesteps 30000000 \
        --out runs/fast1
    PYTHONPATH=python-env/src python -m joker_env.fast_ppo --eval runs/fast1/ckpt_latest.pt --episodes 300
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from joker_env.client import JokerEnvClient
from joker_env import methods as M
from joker_env import training_contract as TC
from joker_env.encoder import SchemaEncoder
from joker_env.env import (
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    ACTION_TYPE_COUNT,
    ACTION_TYPE_SELECT,
    HAND_SIZE,
    TOTAL_OBS_SIZE,
    _info_to_dict,
    apply_step_limit_truncation,
)
from joker_env.obs_layout import PARAM_COLUMN
from joker_env.obs_schema import COMPACT_SIZE
from joker_env.proto import joker_guide_pb2
from joker_env.reward import _STEP_INFO_FIELDS, RewardCalculator, step_info_from_fields

# ============================================================================
# 動作頭（MultiDiscrete）→ padded (頭數, 最大頭寬) 索引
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
for _t, _col in PARAM_COLUMN.items():
    _HEAD_OWNER[_col] = _t


def collect_episodes(
    step_fn, obs, mask, episodes: int, n_envs: int
) -> List[Dict[str, Any]]:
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
    """遊戲規則版本；寫進 checkpoint 與結果檔，不同版本的結果不可比較。
    優先用 joker_core.ENGINE_VERSION；沒裝 joker_core（gRPC 後端）時用同一個 commit 產生的 obs_schema.ENGINE_VERSION
    """
    try:
        import joker_core

        return str(getattr(joker_core, "ENGINE_VERSION", "unknown"))
    except ImportError:
        from joker_env.obs_schema import ENGINE_VERSION

        return ENGINE_VERSION


def layout_fingerprint() -> str:
    """觀測版面與動作頭的指紋（checkpoint 的網路形狀取決於它）"""
    import hashlib

    from joker_env.obs_schema import SCHEMA

    return hashlib.sha256(
        repr((SCHEMA, list(ACTION_PARAM_SIZES))).encode()
    ).hexdigest()[:16]


def check_engine_compatible(ck: Dict[str, Any], what: str) -> None:
    """checkpoint 的引擎版本與目前不同大版本（觀測 / 動作版面不同）時拒絕續訓或評估。
    有版面指紋時以指紋為準（與版本號無關，例如 gRPC 後端的舊 checkpoint 記成 unknown）"""
    saved = str(ck.get("engine_version", "unknown"))
    now = engine_version()
    if "architecture_fingerprint" in ck:
        if ck["architecture_fingerprint"] != TC.architecture_fingerprint(ck["args"]):
            raise ValueError(
                f"{what}: checkpoint architecture metadata does not match its configuration"
            )
    if "layout" in ck:
        if ck["layout"] != layout_fingerprint():
            raise SystemExit(
                f"{what}: checkpoint observation / action layout differs from this engine ({saved} vs {now})"
            )
        return

    def major_minor(v: str) -> str:
        return ".".join(v.split("-")[0].split(".")[:2])

    if "unknown" in (saved, now) or major_minor(saved) != major_minor(now):
        raise SystemExit(
            f"{what}: checkpoint engine {saved} does not match this engine {now}; "
            "observation / action layouts differ between engine releases"
        )


def match_optimizer_state(
    opt: torch.optim.Optimizer, osd: Dict[str, Any]
) -> Dict[str, Any]:
    """接續訓練時 --align-dims 與 checkpoint 不同：第一層權重由 ActorCritic 的載入 hook 補 0 欄或切掉，
    Adam 的 exp_avg / exp_avg_sq 也要照同樣方式調整（補的欄狀態是 0，與從未更新過一致）"""
    params = [p for g in opt.param_groups for p in g["params"]]
    for i, st in osd.get("state", {}).items():
        p = params[int(i)]
        for k in ("exp_avg", "exp_avg_sq"):
            t = st.get(k)
            if (
                t is None
                or t.shape == p.shape
                or t.dim() != 2
                or t.shape[0] != p.shape[0]
            ):
                continue
            if t.shape[1] < p.shape[1]:
                st[k] = torch.cat(
                    [t, t.new_zeros(t.shape[0], p.shape[1] - t.shape[1])], 1
                )
            else:
                st[k] = t[:, : p.shape[1]].contiguous()
    return osd


def entropy_coef(
    num_steps: int,
    start_steps: int,
    steps_this_run: int,
    ent_start: float,
    ent_final: float,
) -> float:
    """餘弦熵排程。與 HSM-16 相同的修正：進度用「絕對步數 / (續訓起點 + 本次步數)」，
    中斷後以剩餘步數續訓時排程接著走，而不是從 ent_start 重新開始。"""
    progress = min(1.0, num_steps / max(1, start_steps + steps_this_run))
    return ent_final + 0.5 * (ent_start - ent_final) * (
        1 + math.cos(math.pi * progress)
    )


class MaskedMultiCategorical:
    """所有 MultiDiscrete 頭一次完成的遮罩分佈（全被遮的頭 → 對真實選項均勻，與 SB3 相同）"""

    def __init__(
        self,
        lg: torch.Tensor,
        mask_flat: torch.Tensor,
        gather: torch.Tensor,
        real: torch.Tensor,
    ):
        """lg: (B, H, MAX_HEAD) 已 padding 的 logits（見 ActorCritic._trunk；或用 from_flat_logits 從遮罩維度轉換）"""
        b = lg.shape[0]
        pad_mask = torch.zeros((b, 1), device=mask_flat.device, dtype=torch.bool)
        mk = torch.cat([mask_flat, pad_mask], 1)[:, gather]
        none_legal = ~mk.any(-1, keepdim=True)
        # 全被遮的頭：取樣時對真實選項均勻；log-prob 與 entropy 記為 0（與 SB3 在 float32 下的實際行為一致，
        # 該頭不貢獻梯度）
        self.active = (~none_legal).squeeze(-1).float()  # (B, H)
        mk = torch.where(none_legal, real.unsqueeze(0).expand_as(mk), mk)
        lg = torch.where(none_legal, torch.zeros_like(lg), lg)
        self.logits = torch.where(mk, lg, torch.full_like(lg, -1e8))
        self.log_p = torch.log_softmax(self.logits, -1)

    @classmethod
    def from_flat_logits(
        cls,
        logits_flat: torch.Tensor,
        mask_flat: torch.Tensor,
        gather: torch.Tensor,
        real: torch.Tensor,
    ):
        pad = torch.zeros(
            (logits_flat.shape[0], 1),
            device=logits_flat.device,
            dtype=logits_flat.dtype,
        )
        return cls(torch.cat([logits_flat, pad], 1)[:, gather], mask_flat, gather, real)

    def sample(self) -> torch.Tensor:
        u = torch.rand_like(self.log_p).clamp_(1e-10, 1.0)
        return torch.argmax(self.log_p - torch.log(-torch.log(u)), -1)  # Gumbel-max

    def mode(self) -> torch.Tensor:
        return torch.argmax(self.log_p, -1)

    def log_prob_heads(self, actions: torch.Tensor) -> torch.Tensor:
        return (
            self.log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1) * self.active
        )  # (B, H)

    def entropy_heads(self) -> torch.Tensor:
        p = self.log_p.exp()
        return -(p * self.log_p).sum(-1) * self.active  # (B, H)


# ============================================================================
# 網路（等同 JokerFeaturesExtractor + SB3 MultiInputPolicy 預設結構）
# ============================================================================
class Encoder(SchemaEncoder):
    """完整觀測的編碼器（依觀測版面；見 joker_env.encoder）"""

    def __init__(self, align: int = 0, **kw):
        super().__init__(compact=False, align=align, **kw)


COMPACT_OBS_SIZE = COMPACT_SIZE  # 與 Rust observation::COMPACT_OBS_SIZE 相同


class CompactEncoder(SchemaEncoder):
    """緊湊觀測（id 欄位只佔一格）的編碼器：輸出與 Encoder(完整觀測) 完全相同，權重可以互相載入"""

    def __init__(self, align: int = 0, **kw):
        super().__init__(compact=True, align=align, **kw)


def _mlp(
    inp: int, arch: List[int], pad: int = 0, act: str = "tanh"
) -> Tuple[nn.Sequential, int]:
    """pad > 0：第一層的輸入多 pad 欄恆為 0 的特徵（對齊用）。先照原寬度建立與初始化（亂數消耗與不對齊時完全相同），
    再補 pad 個 0 欄：補的欄乘到的輸入恆為 0，梯度恆為 0，Adam 也不會動它們，所以網路的函數與學習都不變。"""
    layers: List[nn.Module] = []
    for i, h in enumerate(arch):
        lin = nn.Linear(inp, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        if i == 0 and pad:
            lin.weight = nn.Parameter(
                torch.cat([lin.weight.data, lin.weight.data.new_zeros(h, pad)], 1)
            )
            lin.in_features = inp + pad
        layers += [lin, M.activation(act)]
        inp = h
    return nn.Sequential(*layers), inp


class ActorCritic(nn.Module):
    def __init__(
        self,
        net_arch: List[int],
        compact: bool = False,
        shared_trunk: bool = False,
        align: int = 0,
        activation: str = "tanh",
        value_mode: str = "mse",
        embed_small: bool = False,
        deep_sets: bool = False,
        entity_attention: bool = False,
        hazard_head: bool = False,
        entity_mask: bool = False,
        entity_hand_pool: bool = False,
        entity_cross: bool = False,
        entity_direct: bool = False,
        pointer_head: bool = False,
        score_head: bool = False,
        blind_head: bool = False,
    ):
        super().__init__()
        self.value_mode = value_mode
        self.compact = compact
        self.shared_trunk = shared_trunk
        self.align = align
        if pointer_head and not (entity_attention and entity_mask):
            raise ValueError("pointer_head requires entity_attention and entity_mask")
        self.obs_dim = COMPACT_OBS_SIZE if compact else TOTAL_OBS_SIZE
        from joker_env.encoder import EMBED_DIMS_SMALL

        enc_kw = dict(
            embed_dims=EMBED_DIMS_SMALL if embed_small else None,
            deep_sets=deep_sets,
            entity_attention=entity_attention,
            entity_mask=entity_mask,
            entity_hand_pool=entity_hand_pool,
            entity_cross=entity_cross,
            entity_direct=entity_direct,
        )
        self.encoder = (
            CompactEncoder(align, **enc_kw) if compact else Encoder(align, **enc_kw)
        )
        real, pad = self.encoder.out_dim - self.encoder.pad, self.encoder.pad
        self.pi_net, d = _mlp(real, net_arch, pad, activation)
        # shared_trunk：policy 與 value 共用同一個 MLP（實驗選項，預設關；SB3 預設是兩個獨立的 MLP）
        self.vf_net, d2 = (
            (self.pi_net, d) if shared_trunk else _mlp(real, net_arch, pad, activation)
        )
        self.action_head = nn.Linear(d, ACTION_MASK_SIZE)
        # value_mode（方法篩選，預設 mse）：huber / symlog / hlgauss（分類式 value）/ popart；value() 一律回傳原尺度
        self.hl = M.HLGauss() if value_mode == "hlgauss" else None
        self.value_head = nn.Linear(d2, self.hl.n_bins if self.hl else 1)
        if self.hl is not None:
            self.register_buffer("hl_edges", self.hl.edges.clone(), persistent=False)
            self.register_buffer(
                "hl_centers", self.hl.centers.clone(), persistent=False
            )
        self.popart = M.PopArt() if value_mode == "popart" else None
        # 0.10：離散時間存活風險輔助頭（預測 Ante 1..8 的條件存活機率；不影響推論路徑與 CUDA Graph）
        self.hazard_head = nn.Linear(d2, 8) if hazard_head else None
        nn.init.orthogonal_(self.action_head.weight, 0.01)
        nn.init.zeros_(self.action_head.bias)
        nn.init.orthogonal_(self.value_head.weight, 1.0)
        nn.init.zeros_(self.value_head.bias)
        if self.hazard_head is not None:
            nn.init.orthogonal_(self.hazard_head.weight, 0.5)
            nn.init.zeros_(self.hazard_head.bias)
        # Optional heads are initialized after the legacy policy/value modules.
        # Score conditions on the actually relevant action parameters only.
        self.score_head = (
            nn.Linear(self.encoder.out_dim + N_HEADS, 1) if score_head else None
        )
        self.blind_head = nn.Linear(self.encoder.out_dim, 1) if blind_head else None
        self.pointer_queries = nn.ModuleDict()
        self.pointer_groups = {
            "buy": (5, "shop"),
            "sell": (8, "joker"),
            "pick": (13, "pack"),
            "use": (10, "consumable"),
            "sell_c": (16, "consumable"),
        }
        if pointer_head:
            from joker_env.encoder import ENTITY_ATTN_DIM

            for name in self.pointer_groups:
                self.pointer_queries[name] = nn.Linear(ENTITY_ATTN_DIM, ENTITY_ATTN_DIM)
        self.register_buffer(
            "action_denominator",
            torch.tensor(ACTION_PARAM_SIZES).sub(1).clamp_min(1),
            persistent=False,
        )
        self.register_buffer("gather", torch.as_tensor(_gather))
        self.register_buffer("real", torch.as_tensor(_real))
        self.register_buffer("head_owner", torch.as_tensor(_HEAD_OWNER))
        # 對齊時輸出頭補成 8 的倍數列（0.5：23×17 = 391 → 392；0.6：23×18 = 414 → 416），多的列權重恆為 0、算完就切掉
        self.head_pad = ((-(N_HEADS * MAX_HEAD)) % 8) if align else 0
        self.register_load_state_dict_pre_hook(self._match_first_layer)

    @staticmethod
    def _match_first_layer(module, state_dict, prefix, *args, **kwargs):
        """對齊與不對齊的 checkpoint 可以互相載入：第一層權重補 0 欄或切掉（切掉的欄必須全是 0）"""
        for net in ("pi_net", "vf_net"):
            key = f"{prefix}{net}.0.weight"
            if key not in state_dict:
                continue
            w, want = state_dict[key], getattr(module, net)[0].in_features
            real = module.encoder.out_dim - module.encoder.pad  # 不含對齊補零的特徵寬度
            # 只處理「同一個觀測、只差對齊補零」的情況（未對齊 ↔ 對齊、或兩種對齊寬度之間）：checkpoint 至少有 real 欄，
            # 而且 real 之後全是 0。其他寬度（例如別的引擎版本的觀測）不動，照常由 load_state_dict 報錯
            if w.shape[1] != want and w.shape[1] >= real and not w[:, real:].any():
                w = w[:, :real]
                state_dict[key] = torch.cat(
                    [w, w.new_zeros(w.shape[0], want - real)], 1
                ).contiguous()

    amp: bool = False
    encoder_amp: bool = False  # opt-in B1, with the legacy FP32 encoder retained as B0
    amp_dtype: torch.dtype = torch.float16

    def configure_precision(self, amp=False, encoder_amp=False, amp_dtype="fp16"):
        if amp_dtype not in ("fp16", "bf16"):
            raise ValueError("amp_dtype must be fp16 or bf16")
        if encoder_amp and not amp:
            raise ValueError("encoder_amp requires amp")
        self.amp = bool(amp)
        self.encoder_amp = bool(encoder_amp)
        self.amp_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(
            "cuda",
            dtype=self.amp_dtype,
            enabled=self.amp and self.encoder_amp and obs.is_cuda,
        ):
            return self.encoder(obs)

    def _encode_policy(self, obs):
        with torch.autocast(
            "cuda",
            dtype=self.amp_dtype,
            enabled=self.amp and self.encoder_amp and obs.is_cuda,
        ):
            if self.pointer_queries:
                return self.encoder.forward_entities(obs)
            return self.encoder(obs), None, None, None

    def _padded_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """把 action head 的「權重」gather 成 (H*MAX_HEAD) 列：數學上等同先算完整 logits 再 gather，
        但 backward 變成對 (H·MAX_HEAD × hidden) 權重的 index，而非對 (B × H·MAX_HEAD) 活化值（profiler：IndexBackward 佔 10%）
        """
        w = torch.cat(
            [
                self.action_head.weight,
                self.action_head.weight.new_zeros(1, self.action_head.in_features),
            ],
            0,
        )
        b = torch.cat([self.action_head.bias, self.action_head.bias.new_zeros(1)], 0)
        idx = self.gather.reshape(-1)
        w, b = w[idx], b[idx]
        if self.head_pad:
            w = torch.cat([w, w.new_zeros(self.head_pad, w.shape[1])], 0)
            b = torch.cat([b, b.new_zeros(self.head_pad)], 0)
        return w, b

    @classmethod
    def from_checkpoint_args(cls, args: Dict[str, Any], compact: bool) -> "ActorCritic":
        return cls(
            args["net_arch"],
            compact=compact,
            shared_trunk=bool(args.get("shared_trunk", False)),
            align=int(args.get("align_dims", 0) or 0),
            activation=args.get("activation", "tanh") or "tanh",
            value_mode=args.get("value_mode", "mse") or "mse",
            embed_small=bool(args.get("embed_small", False)),
            deep_sets=bool(args.get("deep_sets", False)),
            entity_attention=bool(args.get("entity_attention", False)),
            hazard_head=float(args.get("hazard_coef", 0.0) or 0.0) > 0.0,
            entity_mask=bool(args.get("entity_mask", False)),
            entity_hand_pool=bool(args.get("entity_hand_pool", False)),
            entity_cross=bool(args.get("entity_cross", False)),
            entity_direct=bool(args.get("entity_direct", False)),
            pointer_head=bool(args.get("pointer_head", False)),
            score_head=float(args.get("aux_score_coef", 0.0) or 0.0) > 0.0,
            blind_head=float(args.get("aux_blind_coef", 0.0) or 0.0) > 0.0,
        )

    def _autocast(self, on_cuda: bool):
        return torch.autocast(
            "cuda", dtype=self.amp_dtype, enabled=self.amp and on_cuda
        )

    def _logits_from(self, h: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        w, b = self._padded_head()
        with self._autocast(on_cuda):
            logits = nn.functional.linear(h, w, b)
        if self.head_pad:
            logits = logits[:, : N_HEADS * MAX_HEAD]
        return logits.float().reshape(h.shape[0], N_HEADS, MAX_HEAD)

    def _value_from(self, h: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        return self.value_of_raw(self._value_raw_from(h, on_cuda))

    def _value_raw_from(self, h: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        with self._autocast(on_cuda):
            raw = self.value_head(h)
        raw = raw.float()
        return raw if self.hl is not None else raw.squeeze(-1)

    def value_of_raw(self, raw: torch.Tensor) -> torch.Tensor:
        """value head 的原始輸出 → 原尺度的 value（GAE、bootstrap 用）"""
        if self.value_mode == "symlog":
            return M.symexp(raw)
        if self.hl is not None:
            return M.symexp((torch.softmax(raw, -1) * self.hl_centers).sum(-1))
        if self.popart is not None:
            return raw * self.popart.sigma + self.popart.mu
        return raw

    def value_loss(
        self, raw: torch.Tensor, ret: torch.Tensor, old_v: torch.Tensor, clip_vf: float
    ) -> torch.Tensor:
        """各 value_mode 的損失（每筆一個數，呼叫端取平均 / 加權）"""
        if self.hl is not None:
            z = M.symlog(ret).clamp(self.hl.lo + 1e-4, self.hl.hi - 1e-4).unsqueeze(-1)
            cdf = torch.special.erf(
                (self.hl_edges - z) / (math.sqrt(2.0) * self.hl.sigma)
            )
            tgt = cdf[..., 1:] - cdf[..., :-1]
            tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-8)
            return -(tgt * torch.log_softmax(raw, -1)).sum(-1)
        if self.value_mode == "symlog":
            pred, target, old = raw, M.symlog(ret), M.symlog(old_v)
        elif self.popart is not None:
            sig, mu = self.popart.sigma, self.popart.mu
            pred, target, old = raw, (ret - mu) / sig, (old_v - mu) / sig
        else:
            pred, target, old = self.value_of_raw(raw), ret, old_v
        if clip_vf > 0:
            pred = old + (pred - old).clamp(-clip_vf, clip_vf)
        if self.value_mode == "huber":
            return nn.functional.smooth_l1_loss(
                pred, target, reduction="none", beta=1.0
            )
        return (target - pred) ** 2

    def _hidden(self, net: nn.Module, f: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        with self._autocast(on_cuda):
            return net(f)

    def _logits(self, f: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        return self._logits_from(self._hidden(self.pi_net, f, on_cuda), on_cuda)

    def _value(self, f: torch.Tensor, on_cuda: bool) -> torch.Tensor:
        return self._value_from(self._hidden(self.vf_net, f, on_cuda), on_cuda)

    def _trunk(self, obs: torch.Tensor):
        logits, raw, _ = self._forward_parts(obs)
        return logits, self.value_of_raw(raw)

    def _pointer_logits(self, logits, context, entities, on_cuda):
        if not self.pointer_queries:
            return logits
        replacements = {}
        for name, (action_type, group) in self.pointer_groups.items():
            with self._autocast(on_cuda):
                query = self.pointer_queries[name](context)
                score = (entities[group] * query.unsqueeze(1)).sum(-1) / math.sqrt(
                    query.shape[-1]
                )
            col = PARAM_COLUMN[action_type]
            if score.shape[1] != ACTION_PARAM_SIZES[col]:
                raise ValueError(
                    f"pointer slot count does not match action head: {name}"
                )
            replacements[col] = nn.functional.pad(
                score.float(), (0, MAX_HEAD - score.shape[1])
            )
        return torch.stack(
            [replacements.get(i, logits[:, i]) for i in range(N_HEADS)], dim=1
        )

    def _forward_parts(self, obs):
        f, context, entities, _ = self._encode_policy(obs)
        on_cuda = obs.is_cuda
        hp = self._hidden(self.pi_net, f, on_cuda)
        hv = hp if self.shared_trunk else self._hidden(self.vf_net, f, on_cuda)
        logits = self._pointer_logits(
            self._logits_from(hp, on_cuda), context, entities, on_cuda
        )
        return logits, self._value_raw_from(hv, on_cuda), f

    def _trunk_features(self, f: torch.Tensor, on_cuda: bool):
        # 試過把 pi / vf 第一層拼成一個 GEMM：T4 上端到端沒有差別（2026-12-12，各 2 次 12M 步），所以維持兩個
        if self.shared_trunk:  # 共用的 MLP 只跑一次
            h = self._hidden(self.pi_net, f, on_cuda)
            return self._logits_from(h, on_cuda), self._value_from(h, on_cuda)
        return self._logits(f, on_cuda), self._value(f, on_cuda)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        logits, value = self._trunk(obs)
        return MaskedMultiCategorical(logits, mask, self.gather, self.real), value

    def forward_raw(self, obs: torch.Tensor, mask: torch.Tensor):
        """與 forward 相同，但 value 回傳 value head 的原始輸出（給 value_loss）"""
        dist, raw, _ = self.forward_raw_features(obs, mask)
        return dist, raw

    def forward_raw_features(self, obs, mask):
        """Expose this forward's features for immediate auxiliary labels."""
        logits, raw, features = self._forward_parts(obs)
        return (
            MaskedMultiCategorical(logits, mask, self.gather, self.real),
            raw,
            features,
        )

    def score_prediction(self, features, actions):
        if self.score_head is None:
            raise ValueError("score head is disabled")
        conditioned = actions.float() / self.action_denominator
        conditioned = conditioned * self.head_weights(actions, True)
        with self._autocast(features.is_cuda):
            result = self.score_head(torch.cat((features, conditioned), dim=-1))
        return result.float().squeeze(-1)

    def blind_prediction(self, obs):
        if self.blind_head is None:
            raise ValueError("blind head is disabled")
        features = self.encode(obs)
        with self._autocast(obs.is_cuda):
            result = self.blind_head(features)
        return result.float().squeeze(-1)

    def policy(self, obs: torch.Tensor, mask: torch.Tensor) -> MaskedMultiCategorical:
        """只算動作分佈（不跑 value 的 MLP；評估與診斷用）"""
        f, context, entities, _ = self._encode_policy(obs)
        logits = self._pointer_logits(
            self._logits(f, obs.is_cuda), context, entities, obs.is_cuda
        )
        return MaskedMultiCategorical(logits, mask, self.gather, self.real)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self._value(self.encode(obs), obs.is_cuda)

    def head_weights(self, actions: torch.Tensor, relevant_only: bool) -> torch.Tensor:
        """(B, 頭數) 權重：預設全 1（與 SB3 相同）；relevant_only 時只計入被 action_type 使用的頭"""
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

    def __init__(
        self,
        model: "ActorCritic",
        n: int,
        relevant: bool,
        dev: torch.device,
        compile_fn: bool = False,
        qmc: bool = False,
    ):
        # compile_fn：用 Inductor 融合「encoder→MLP→遮罩 log-softmax」與「取樣後的 log-prob／動作打包」兩段確定性計算；
        # Gumbel 雜訊（torch.rand_like）留在 eager，讓 CUDA Graph 每次 replay 都推進 philox 狀態
        self._pre = self._pre_impl
        self._post = self._post_impl
        if compile_fn:
            self._pre = torch.compile(
                self._pre_impl, dynamic=False, mode="max-autotune-no-cudagraphs"
            )
            self._post = torch.compile(
                self._post_impl, dynamic=False, mode="max-autotune-no-cudagraphs"
            )
        self.obs = torch.zeros((n, model.obs_dim), device=dev)
        self.mask = torch.ones((n, ACTION_MASK_SIZE), dtype=torch.bool, device=dev)
        self.bits = torch.as_tensor(_BITS, device=dev)
        self.col_table = torch.as_tensor(_PARAM_COL, device=dev)
        # --qmc-sampling：Gumbel 雜訊用 scrambled Sobol 點 + 每步一個隨機平移（Cranley-Patterson），環境之間分層而非獨立
        self.sobol = (
            M.sobol_table(n, N_HEADS * MAX_HEAD, dev).view(n, N_HEADS, MAX_HEAD)
            if qmc
            else None
        )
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
        # value 在 rollout 時一起算：試過 rollout 只算 policy、value 事後一次大批算，T4 上端到端反而慢 5%
        # （rollout 的時間主要不在 GPU 計算，事後那一批卻加在更新上；2026-12-12，各 2 次 12M 步）
        dist, v = model(obs, mask)
        return dist.log_p, dist.active, v

    @staticmethod
    def _post_impl(model, log_p, active, u, relevant: bool, bits, col_table):
        act = torch.argmax(
            log_p - torch.log(-torch.log(u)), -1
        )  # Gumbel-max（與 MaskedMultiCategorical.sample 相同）
        w = model.head_weights(act, relevant)
        logp = (log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1) * active * w).sum(-1)
        packed = pack_actions_torch(act, bits, col_table)  # 動作打包也在 graph 內完成
        return act, logp, packed

    def _body(self, model, relevant):
        log_p, active, v = self._pre(model, self.obs, self.mask)
        if self.sobol is not None:
            u = torch.remainder(self.sobol + torch.rand_like(log_p[:1]), 1.0).clamp_(
                1e-10, 1.0
            )
        else:
            u = torch.rand_like(log_p).clamp_(1e-10, 1.0)
        act, logp, packed = self._post(
            model, log_p, active, u, relevant, self.bits, self.col_table
        )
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

    def __init__(
        self, model, opt, bufs, a, dev, compile_loss: bool = False, auxiliary=None
    ):
        self.model, self.opt, self.a = model, opt, a
        self.auxiliary = auxiliary
        # Inductor 融合 loss 區塊（encoder→MLP→遮罩分佈→PPO loss）；profiler：elementwise 佔 GPU 時間 43.6%
        self._loss = (
            torch.compile(
                self._loss_impl, dynamic=False, mode="max-autotune-no-cudagraphs"
            )
            if compile_loss
            else self._loss_impl
        )
        (
            self.f_obs,
            self.f_mask,
            self.f_act,
            self.f_logp,
            self.f_adv,
            self.f_ret,
            self.f_val,
        ) = bufs[:7]
        self.f_w = bufs[7] if len(bufs) > 7 else None  # --is-subsample 的每筆權重
        self.idx = torch.zeros(a.batch_size, dtype=torch.long, device=dev)
        self.ent_coef = torch.zeros((), device=dev)
        self.inv_scale = torch.ones((), device=dev)
        # 動態 loss scale，語義與 torch.amp.GradScaler 預設相同（init 2^16、非有限 ×0.5、連續 2000 步有限 ×2），
        # 但不需要額外同步：判斷所需的「梯度是否有限」本來就隨 KL 一起讀回
        fp16 = model.amp and model.amp_dtype == torch.float16
        self.scale_value = (
            (2.0**16 if getattr(a, "dynamic_loss_scale", False) else 2.0**12)
            if fp16
            else 1.0
        )
        self.inv_scale.fill_(1.0 / self.scale_value)
        self.dynamic = bool(fp16 and getattr(a, "dynamic_loss_scale", False))
        self.good_steps = 0
        self.params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("hazard_head.")
        ]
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
        plain_value = m.value_mode == "mse"
        if self.auxiliary is not None:
            dist, raw, features = m.forward_raw_features(
                self.f_obs[mb], self.f_mask[mb]
            )
            v = m.value_of_raw(raw)
        elif plain_value:
            dist, v = m(self.f_obs[mb], self.f_mask[mb])
        else:
            dist, raw = m.forward_raw(self.f_obs[mb], self.f_mask[mb])
        act = self.f_act[mb]
        w = m.head_weights(act, a.relevant_heads)
        new_logp = (dist.log_prob_heads(act) * w).sum(-1)
        ent = (dist.entropy_heads() * w).sum(-1).mean()
        log_ratio = new_logp - self.f_logp[mb]
        ratio = log_ratio.exp()
        madv = self.f_adv[mb]
        if a.normalize_advantage:
            madv = (
                (madv - madv.mean()) / (madv.std() + 1e-8) if madv.numel() > 1 else madv
            )
        pg_each = torch.max(
            -madv * ratio, -madv * ratio.clamp(1 - a.clip_range, 1 + a.clip_range)
        )
        old_v = self.f_val[mb]
        if plain_value:
            if a.clip_range_vf > 0:
                v = old_v + (v - old_v).clamp(-a.clip_range_vf, a.clip_range_vf)
            vf_each = (self.f_ret[mb] - v) ** 2
        else:
            vf_each = m.value_loss(raw, self.f_ret[mb], old_v, a.clip_range_vf)
        if self.f_w is not None:  # --is-subsample：反機率權重
            wmb = self.f_w[mb]
            pg, vf = (pg_each * wmb).mean(), (vf_each * wmb).mean()
        else:
            pg, vf = pg_each.mean(), vf_each.mean()
        loss = pg + a.vf_coef * vf - ent_coef * ent
        if self.auxiliary is not None:
            loss = loss + self.auxiliary.loss(m, features, act, mb)
        kl = ((ratio.detach() - 1) - log_ratio.detach()).mean()
        clipfrac = ((ratio.detach() - 1).abs() > a.clip_range).float().mean()
        return loss, torch.stack(
            [
                kl,
                pg.detach(),
                vf.detach(),
                ent.detach(),
                clipfrac,
                M.ess_fraction(log_ratio),
            ]
        )

    def _body(self) -> torch.Tensor:
        loss, st = self._loss(self.idx, self.ent_coef)
        (loss / self.inv_scale).backward()
        total_norm = self._unscale_and_clip()
        valid = torch.isfinite(total_norm) & torch.isfinite(loss.detach())
        return torch.cat([st, valid.float().unsqueeze(0)])

    def _unscale_and_clip(self) -> torch.Tensor:
        """等同「grads *= inv_scale；clip_grad_norm_(max_grad_norm)」，但只掃過梯度一次（省一次完整的 grad 讀寫）。
        inv_scale 是 2 的冪次 ⇒ 在縮放後的梯度上算 norm 再乘 inv_scale、以及 g·(inv_scale·coef) 都與兩步版本逐位元相同。
        """
        grads = [p.grad for p in self.params]
        total = (
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
            * self.inv_scale
        )
        coef = torch.clamp(self.a.max_grad_norm / (total + 1e-6), max=1.0)
        torch._foreach_mul_(grads, coef * self.inv_scale)
        return total

    def step(self, mb: torch.Tensor) -> Tuple[str, List[float]]:
        self.idx.copy_(mb)
        self.graph.replay()
        out = self.out.tolist()  # 每個 minibatch 唯一的同步點
        if self.a.target_kl > 0 and out[0] > 1.5 * self.a.target_kl:
            return "early", out
        if (
            getattr(self.a, "ess_stop", 0.0) > 0 and out[5] < self.a.ess_stop
        ):  # Kish ESS 太低就停（取代 / 搭配 KL）
            return "early", out
        if (
            out[6] < 0.5
        ):  # 梯度非有限：跳過這步並降低 loss scale（僅 FP16 會發生；夾在 [1, 2^24] 防 1/scale 溢位）
            self.scale_value = max(1.0, self.scale_value * 0.5)
            self.inv_scale.fill_(1.0 / self.scale_value)
            self.good_steps = 0
            return "skip", out
        self.opt.step()
        if self.dynamic:
            self.good_steps += 1
            if self.good_steps >= 2000:
                self.scale_value = min(2.0**24, self.scale_value * 2.0)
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

    def __init__(
        self,
        model,
        opt,
        bufs,
        a,
        dev,
        n_minibatches: int,
        compile_loss: bool = False,
        auxiliary=None,
    ):
        self.n_mb = n_minibatches
        if getattr(a, "dynamic_loss_scale", False):
            raise ValueError(
                "--epoch-graph 目前只支援固定 loss scale（--no-dynamic-loss-scale）"
            )
        if n_minibatches * a.batch_size != a.n_envs * a.n_steps:
            raise ValueError("--epoch-graph 需要 n_envs*n_steps 能被 batch_size 整除")
        self.perm = torch.zeros(
            n_minibatches * a.batch_size, dtype=torch.long, device=dev
        )
        self.stop = torch.zeros((), device=dev)
        self.skip = torch.zeros((), device=dev)
        self.acc = torch.zeros(6, device=dev)
        self.n_ok = torch.zeros((), device=dev)
        self.n_attempted = torch.zeros((), device=dev)
        self.n_nonfinite = torch.zeros((), device=dev)
        self.last_counts = {"attempted": 0, "nonfinite": 0}
        self.kl_limit = 1.5 * a.target_kl if a.target_kl > 0 else float("inf")
        opt.found_inf = self.skip  # fused Adam 讀這個 tensor：1 ⇒ 跳過更新、回滾 step
        super().__init__(
            model, opt, bufs, a, dev, compile_loss=compile_loss, auxiliary=auxiliary
        )

    def _minibatch(self, k: int) -> None:
        a = self.a
        # 複製到固定的 idx buffer：每個 minibatch 都用同一個 tensor，torch.compile 不會因 view offset 重新編譯
        self.idx.copy_(self.perm[k * a.batch_size : (k + 1) * a.batch_size])
        loss, st = self._loss(self.idx, self.ent_coef)
        torch._foreach_zero_([p.grad for p in self.params])
        (loss / self.inv_scale).backward()
        total_norm = self._unscale_and_clip()
        nonfinite = (
            ~(torch.isfinite(total_norm) & torch.isfinite(loss.detach()))
        ).float()
        self.n_attempted.add_(1.0 - self.stop)
        self.stop.copy_(torch.maximum(self.stop, (st[0] > self.kl_limit).float()))
        self.skip.copy_(torch.maximum(self.stop, nonfinite))
        self.n_nonfinite.add_(nonfinite * (1.0 - self.stop))
        self.opt.step()
        ok = 1.0 - self.skip
        # NaN * 0 is still NaN: skipped minibatches must not poison summaries.
        self.acc.add_(torch.where(ok > 0.5, st, torch.zeros_like(st)))
        self.n_ok.add_(ok)
        # 非有限（且未停止）⇒ loss scale 減半 ⇔ inv_scale 加倍（上限 1）
        self.inv_scale.copy_(
            torch.clamp(self.inv_scale * (1.0 + nonfinite * (1.0 - self.stop)), max=1.0)
        )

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
        vals = torch.cat(
            [
                self.acc,
                self.n_ok.unsqueeze(0),
                self.stop.unsqueeze(0),
                self.n_attempted.unsqueeze(0),
                self.n_nonfinite.unsqueeze(0),
            ]
        ).tolist()
        self.last_counts = {"attempted": int(vals[8]), "nonfinite": int(vals[9])}
        return vals[7] > 0.5, vals[:5], vals[6]

    def reset_stats(self) -> None:
        self.acc.zero_()
        self.n_ok.zero_()
        self.n_attempted.zero_()
        self.n_nonfinite.zero_()
        self.stop.zero_()


# ============================================================================
# 扁平批次環境（gRPC StepBatch；之後由 PyO3 版本替換）
# ============================================================================
_BITS = (1 << np.arange(HAND_SIZE)).astype(np.int64)
_PARAM_FOR_TYPE = dict(PARAM_COLUMN)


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


_PARAM_COL = np.zeros(
    ACTION_TYPE_COUNT, dtype=np.int64
)  # action_type → 參數所在欄（0 = 無參數）
for _t, _c in _PARAM_FOR_TYPE.items():
    _PARAM_COL[_t] = _c


def pack_actions_torch(
    act: torch.Tensor,
    bits: Optional[torch.Tensor] = None,
    col_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """GPU 版 actions_to_type_id：(B, 頭數) → (B, 2) = (action_type, action_id)，只需把 2 欄搬回 CPU。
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
                action=joker_guide_pb2.Action(
                    action_type=int(at[i]), action_id=int(aid[i]), params=[]
                ),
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
                finished.append(
                    {
                        "ret": float(self.ep_ret[i]),
                        "len": int(self.ep_len[i]),
                        "ante": info["ante"],
                        "win": info["game_end"] == 1,
                        "truncated": trunc,
                    }
                )
                self._reset_one(i)
        return (
            self.obs,
            self.mask,
            rewards,
            terminated,
            truncated,
            finished,
            terminal_obs,
        )


class CoreBatchEnv:
    """PyO3 同行程批次環境（joker_core.BatchEnv），介面與 FlatBatchEnv 相同；獎勵仍在 Python 計算"""

    def __init__(
        self,
        n_envs: int,
        seed: Optional[int] = None,
        deck: str = "red",
        stake: str = "white",
    ):
        import joker_core

        assert joker_core.OBS_SIZE == TOTAL_OBS_SIZE, (
            joker_core.OBS_SIZE,
            TOTAL_OBS_SIZE,
        )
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
        obs, mask, ints, floats, done, term = self.core.step(
            at.astype(np.int64), aid.astype(np.int64)
        )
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
                finished.append(
                    {
                        "ret": float(self.ep_ret[i]),
                        "len": int(self.ep_len[i]),
                        "ante": info["ante"],
                        "win": info["game_end"] == 1,
                        "truncated": trunc,
                    }
                )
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

    def __init__(
        self,
        n_envs: int,
        seed: Optional[int] = None,
        compact: bool = False,
        zero_copy: bool = False,
        reward_config: Optional[str] = None,
        deck: str = "red",
        stake: str = "white",
        disable_types: Sequence[int] = (),
        endless: bool = False,
        smart_tarot: bool = False,
        auto_forced: bool = False,
        collect_events: bool = False,
    ):
        import joker_core

        self.n = n_envs
        self.event_fields = tuple(getattr(joker_core, "EVENT_FIELDS", ()))
        self.events = None
        if collect_events:
            if not self.event_fields:
                raise RuntimeError(
                    "Training events require rebuilding joker_core from Engine 0.11 sources"
                )
            self.events = np.zeros((n_envs, len(self.event_fields)), dtype=np.int64)
        # 消融用：把這些動作類型從遮罩拿掉（例如 0.6 的 PLAY_BEST = 17）；訓練與評估都照 checkpoint 的設定
        self.disable_types = sorted({int(t) for t in disable_types})
        self.core = joker_core.BatchEnv(
            n_envs,
            seed=seed,
            compact=compact,
            reward_config=reward_config,
            deck=deck,
            stake=stake,
            endless=endless,
            smart_tarot=smart_tarot,
            auto_forced=auto_forced,
        )
        self.width = self.core.obs_width
        assert self.width == (COMPACT_OBS_SIZE if compact else TOTAL_OBS_SIZE)
        self.zero_copy = zero_copy
        if zero_copy:
            pin = torch.cuda.is_available()
            self.obs_buf = torch.empty(
                (n_envs, self.width), dtype=torch.float32, pin_memory=pin
            )
            self.mask_buf = torch.empty(
                (n_envs, ACTION_MASK_SIZE), dtype=torch.bool, pin_memory=pin
            )
            self.rew = np.zeros(n_envs, dtype=np.float32)
            self.term = np.zeros(n_envs, dtype=bool)
            self.trunc = np.zeros(n_envs, dtype=bool)

    def reset(self, seeds: Optional[List[int]] = None):
        obs, mask, _, _ = self.core.reset(seeds)
        if self.zero_copy:
            self.obs_buf.numpy()[:] = obs
            self.mask_buf.numpy()[:] = mask
            self._drop(self.mask_buf.numpy())
            return self.obs_buf, self.mask_buf
        self._drop(mask)
        return obs, mask

    def _drop(self, mask: np.ndarray) -> None:
        if self.disable_types:
            mask[:, self.disable_types] = False

    def step(self, actions: np.ndarray):
        at, aid = actions_to_type_id(actions)
        return self.step_packed(at, aid)

    def step_packed(self, at: np.ndarray, aid: np.ndarray):
        at = np.ascontiguousarray(at, dtype=np.int64)
        aid = np.ascontiguousarray(aid, dtype=np.int64)
        if self.zero_copy:
            term_obs, fin = self.core.step_fast_into(
                at,
                aid,
                self.obs_buf.numpy(),
                self.mask_buf.numpy(),
                self.rew,
                self.term,
                self.trunc,
                **({"events_out": self.events} if self.events is not None else {}),
            )
            self._drop(self.mask_buf.numpy())
            obs, mask, rew, term, trunc = (
                self.obs_buf,
                self.mask_buf,
                self.rew.copy(),
                self.term.copy(),
                self.trunc.copy(),
            )
        else:
            obs, mask, rew, term, trunc, term_obs, fin = self.core.step_fast(
                at,
                aid,
                **({"events_out": self.events} if self.events is not None else {}),
            )
            self._drop(mask)
        terminal_obs: Dict[int, np.ndarray] = {}
        done_idx = np.flatnonzero(term | trunc)
        if trunc.any():
            for k, i in enumerate(done_idx):
                if trunc[i]:
                    terminal_obs[int(i)] = term_obs[k]
        finished = [
            {
                "ret": float(f[0]),
                "len": int(f[1]),
                "ante": int(f[2]),
                "win": bool(f[3]),
                "truncated": bool(trunc[i]),
                "env": int(i),
            }
            for f, i in zip(fin, done_idx)
        ]
        return obs, mask, rew, term, trunc, finished, terminal_obs


def to_device(x, dev: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dev, non_blocking=True)
    return torch.as_tensor(x, device=dev)


def make_env(
    backend: str,
    port: int,
    n_envs: int,
    seed: Optional[int],
    compact: bool = False,
    zero_copy: bool = False,
    reward_config: Optional[str] = None,
    deck: str = "red",
    stake: str = "white",
    endless: bool = False,
    smart_tarot: bool = False,
    auto_forced: bool = False,
    collect_events: bool = False,
):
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
        return RustBatchEnv(
            n_envs,
            seed=seed,
            compact=compact,
            zero_copy=zero_copy,
            reward_config=reward_config,
            deck=deck,
            stake=stake,
            endless=endless,
            smart_tarot=smart_tarot,
            auto_forced=auto_forced,
            collect_events=collect_events,
        )
    if collect_events:
        raise ValueError(
            "Training event collection is only supported by the pyo3 backend"
        )
    if backend == "pyo3-pyreward":
        return CoreBatchEnv(n_envs, seed=seed, deck=deck, stake=stake)
    assert (
        deck in ("red", "standard") and stake == "white"
    ), "gRPC 後端只支援預設牌組與難度（--deck/--stake 需要 pyo3 後端）"
    return FlatBatchEnv(f"127.0.0.1:{port}", n_envs, seed=seed)


# ============================================================================
# Reward 正規化（等同 VecNormalize(norm_obs=False, norm_reward=True)）
# ============================================================================
class RewardNormalizer:
    def __init__(
        self,
        n: int,
        gamma: float,
        clip: float = 10.0,
        eps: float = 1e-8,
        mode: str = "welford",
        q: float = 0.95,
    ):
        self.gamma, self.clip, self.eps = gamma, clip, eps
        self.ret = np.zeros(n)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4
        # mode "quantile"（方法篩選）：以折扣回報絕對值的移動分位數縮放，取代 Welford 標準差（不受極端贏局影響）
        self.mode, self.q, self.qscale = mode, q, None

    def _update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(), x.var(), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (
            self.var * self.count + bv * bc + d * d * self.count * bc / tot
        ) / tot
        self.count = tot

    def __call__(self, r: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + r
        self._update(self.ret)
        if self.mode == "quantile":
            qv = max(float(np.quantile(np.abs(self.ret), self.q)), 1e-3)
            self.qscale = qv if self.qscale is None else 0.99 * self.qscale + 0.01 * qv
            out = np.clip(r / self.qscale, -self.clip, self.clip)
            self.ret[dones] = 0.0
            return out.astype(np.float32)
        out = np.clip(r / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        self.ret[dones] = 0.0
        return out.astype(np.float32)

    def state_dict(self) -> Dict[str, float]:
        return {
            "mean": self.mean,
            "var": self.var,
            "count": self.count,
            "qscale": self.qscale,
        }

    def load_state_dict(self, d: Dict[str, float]) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]
        self.qscale = d.get("qscale")


# ============================================================================
# 訓練
# ============================================================================
def apply_eager_update(loss, optimizer, parameters, max_grad_norm, scaler=None):
    """One eager optimizer update, including legacy extra stages, or an explicit skip.

    Callers zero existing gradients first. Captured gradient buffers are retained.
    A graph optimizer's found_inf tensor is scoped to its captured step and must
    not suppress a later unrelated eager update.
    """
    parameters = list(parameters)
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    if not bool(torch.isfinite(loss.detach()) & torch.isfinite(norm)):
        if scaler is not None and scaler.is_enabled():
            scaler.update(new_scale=max(1.0, scaler.get_scale() * 0.5))
        return False
    borrowed = {
        name: getattr(optimizer, name)
        for name in ("found_inf", "grad_scale")
        if hasattr(optimizer, name)
    }
    try:
        for name in borrowed:
            delattr(optimizer, name)
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    finally:
        for name, value in borrowed.items():
            setattr(optimizer, name, value)
    return True


def validate_training_options(a):
    """Reject unsupported experiments before creating environments or optimizers."""
    if a.seed is not None and not 0 <= a.seed < 2**64:
        raise ValueError("--seed must be an integer in [0, 2**64)")
    if a.backend not in ("auto", "pyo3"):
        raise ValueError(
            "0.11 training requires the native pyo3 backend: legacy Python-reward / "
            "gRPC adapters do not carry the explicit time-limit reward state. "
            "They remain available for compatibility and differential checks."
        )
    if a.hazard_coef != 0:
        raise ValueError(
            "The legacy --hazard-coef training path is disabled in 0.11: its Ante 8 / "
            "truncation targets are incomplete. Use --aux-blind-coef for the versioned "
            "Blind outcome task. Existing hazard checkpoints remain loadable for inference."
        )
    if a.encoder_amp and not a.amp:
        raise ValueError("--encoder-amp requires --amp")
    if a.aux_diagnostics_interval < 0:
        raise ValueError("--aux-diagnostics-interval must be nonnegative")
    if a.aux_diagnostics_interval and (
        a.cuda_graph or not (a.aux_score_coef or a.aux_blind_coef)
    ):
        raise ValueError(
            "Auxiliary gradient diagnostics require an enabled auxiliary task and eager updates (no --cuda-graph)"
        )
    if a.ppg_aux_epochs > 0 and a.shared_trunk:
        raise ValueError("--ppg-aux-epochs requires an independent value trunk")
    if any(not math.isfinite(x) or x < 0 for x in (a.aux_score_coef, a.aux_blind_coef)):
        raise ValueError("Auxiliary coefficients must be finite and nonnegative")
    if min(a.aux_batch_size, a.aux_max_pending, a.aux_max_ready, a.aux_max_age) < 1:
        raise ValueError(
            "Auxiliary batch, queue capacities, and maximum age must be positive"
        )
    if a.aux_score_coef or a.aux_blind_coef:
        if a.backend not in ("auto", "pyo3"):
            raise ValueError(
                "Joint auxiliary tasks require the pyo3 training-event backend"
            )
        if (
            a.sil_coef
            or a.cem_coef
            or a.ppg_aux_epochs
            or a.critic_warmup_iters
            or a.is_subsample
        ):
            raise ValueError(
                "Joint auxiliary v1 cannot be combined with SIL/CEM/PPG/critic-warmup/"
                "importance subsampling; evaluate these learning changes independently"
            )
        if a.start_mode != "fresh":
            raise ValueError("Joint auxiliary v1 requires --start-mode fresh")
    if a.aux_blind_coef and a.epoch_graph:
        raise ValueError(
            "Delayed Blind batches require minibatch CUDA graphs, not --epoch-graph"
        )
    if (
        min(a.n_envs, a.n_steps, a.batch_size, a.n_epochs, a.timesteps, a.save_interval)
        < 1
    ):
        raise ValueError(
            "Environment, rollout, batch, epoch, training and save sizes must be positive"
        )
    if a.resume and not Path(a.resume).is_file():
        raise FileNotFoundError(a.resume)
    if a.resume and a.init_weights:
        raise ValueError("Choose either --resume or --init-weights")
    if a.init_weights and (Path(a.out) / "ckpt_latest.pt").exists():
        raise ValueError(
            "--init-weights needs a fresh output directory; an existing checkpoint would resume"
        )


def train(a: argparse.Namespace) -> None:
    process_started = time.time()
    validate_training_options(a)
    import joker_core

    if getattr(joker_core, "EVENT_SCHEMA_VERSION", None) != 1:
        raise ValueError(
            "Rebuild joker_core for 0.11 before training; the explicit event / truncation contract is required"
        )
    if a.seed is not None:
        import random

        random.seed(a.seed)
        np.random.seed(a.seed % (2**32))
        torch.manual_seed(a.seed)
    a.deck = a.deck or "red"  # 存進 checkpoint（vars(a)），評估時沿用
    a.stake = a.stake or "white"
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (
        a.amp
        and a.amp_dtype == "bf16"
        and dev.type == "cuda"
        and torch.cuda.get_device_capability(dev)[0] < 8
    ):
        raise ValueError("This CUDA device does not support BF16; use --amp-dtype fp16")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zc = bool(a.zero_copy and dev.type == "cuda")
    collect_events = bool(a.record_events or a.aux_score_coef or a.aux_blind_coef)
    reward_text = None
    if a.reward_config:
        reward_text = Path(a.reward_config).read_text()
        from joker_env.reward import RewardConfig

        print(
            f"reward config {a.reward_config}: {RewardConfig.from_json(reward_text)}",
            flush=True,
        )  # 兩邊都先驗證一次
        os.environ["JOKER_REWARD_CONFIG"] = str(
            Path(a.reward_config).resolve()
        )  # Python 獎勵路徑
    if a.compact_obs:
        assert a.backend in ("pyo3", "auto"), "--compact-obs 需要 pyo3 後端"
    if a.double_buffer:
        assert a.n_envs % 2 == 0
        half = a.n_envs // 2
        env_halves = [
            RustBatchEnv(
                half,
                seed=((a.seed * 2 + k) % (2**64)) if a.seed is not None else None,
                compact=a.compact_obs,
                zero_copy=zc,
                reward_config=reward_text,
                deck=a.deck,
                stake=a.stake,
                disable_types=a.disable_action_types,
                endless=a.endless,
                smart_tarot=a.smart_tarot,
                auto_forced=a.auto_forced,
                collect_events=collect_events,
            )
            for k in range(2)
        ]
        env = None
        if a.start_mode != "fresh":
            if not zc:
                raise SystemExit(
                    "--start-mode 需要 --zero-copy（只在 step_fast_into 路徑實作）"
                )
            for k, e in enumerate(env_halves):
                e.core.set_start_mode(
                    a.start_mode,
                    store_p=a.archive_store_p,
                    restart_p=a.archive_restart_p,
                    min_ante=a.archive_min_ante,
                    by_level=a.archive_by_level,
                    rho=a.plr_rho,
                    reuse=a.seed_reuse,
                    seed=((a.seed or 0) * 2 + k + 1) % (2**64),
                )
    else:
        env = make_env(
            "pyo3",
            a.port,
            a.n_envs,
            a.seed,
            compact=a.compact_obs,
            zero_copy=zc,
            reward_config=reward_text,
            deck=a.deck,
            stake=a.stake,
            endless=a.endless,
            smart_tarot=a.smart_tarot,
            auto_forced=a.auto_forced,
            collect_events=collect_events,
        )
        if a.disable_action_types:
            assert isinstance(
                env, RustBatchEnv
            ), "--disable-action-types 需要 pyo3 後端"
            env.disable_types = sorted(set(a.disable_action_types))
        if a.start_mode != "fresh":
            raise SystemExit("--start-mode 目前需要 --double-buffer --zero-copy")
    model = ActorCritic.from_checkpoint_args(vars(a), a.compact_obs).to(dev)
    model.configure_precision(
        a.amp and dev.type == "cuda", a.encoder_amp and dev.type == "cuda", a.amp_dtype
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=a.learning_rate,
        eps=1e-5,
        fused=dev.type == "cuda",
        capturable=bool(a.epoch_graph and dev.type == "cuda"),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=model.amp and model.amp_dtype == torch.float16
    )
    rnorm = RewardNormalizer(a.n_envs, a.gamma, mode=a.reward_norm)
    num_steps = 0
    resumed_state = {}
    ckpt_path = Path(a.resume) if a.resume else (out_dir / "ckpt_latest.pt")
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        check_engine_compatible(ck, f"resume {ckpt_path}")
        TC.validate_resume(ck, vars(a), reward_text)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(match_optimizer_state(opt, ck["optim"]))
        rnorm.load_state_dict(ck["reward_norm"])
        num_steps = ck["num_timesteps"]
        resumed_state = ck.get("training_state", {})
        if "scaler" in resumed_state:
            scaler.load_state_dict(resumed_state["scaler"])
        print(f"resumed from {ckpt_path} at {num_steps:,} steps")
    elif a.init_weights:
        iw_path = Path(a.init_weights)
        if iw_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(iw_path), device=str(dev))
        else:
            ck = torch.load(iw_path, map_location=dev, weights_only=False)
            sd = ck["model"]
        # 支援 0.6/0.7 (ACTION_MASK_SIZE=77, 18 action types) 無縫遷移至 0.8 (ACTION_MASK_SIZE=78, 新增 index 18 = DISCARD_BEST)
        ah_w = sd.get("action_head.weight")
        if (
            ah_w is not None
            and ah_w.shape[0] == ACTION_MASK_SIZE - 1
            and ACTION_TYPE_COUNT == 19
        ):
            sd = dict(sd)
            sd["action_head.weight"] = torch.cat(
                [ah_w[:18], ah_w.new_zeros(1, ah_w.shape[1]), ah_w[18:]], dim=0
            )
            ah_b = sd["action_head.bias"]
            sd["action_head.bias"] = torch.cat(
                [ah_b[:18], ah_b.new_zeros(1), ah_b[18:]], dim=0
            )
            # 同步更新 buffer（gather / real / head_owner）為新引擎版本形狀
            for bk in ("gather", "real", "head_owner"):
                sd[bk] = model.state_dict()[bk]
            TC.load_warm_start(model, sd)
            print(
                f"transferred 0.6/0.7 weights ({ah_w.shape[0]}→{ACTION_MASK_SIZE} action_head) from {iw_path}",
                flush=True,
            )
        else:
            if iw_path.suffix != ".safetensors":
                check_engine_compatible(ck, f"init-weights {iw_path}")
            transfer = TC.load_warm_start(model, sd)
            print(
                f"initialized model weights from {iw_path}: {transfer} (fresh optimizer and step=0)",
                flush=True,
            )
    start_steps = num_steps
    counters = dict(resumed_state.get("counters", {}))
    for key in (
        "ppo_updates_completed",
        "ppo_updates_skipped_nonfinite",
        "ppo_kl_stops",
        "critic_updates",
        "critic_updates_skipped_nonfinite",
        "extra_updates_completed",
        "extra_updates_skipped_nonfinite",
    ):
        counters.setdefault(key, 0)
    native_steps = resumed_state.get(
        "native_transitions", 0 if not a.auto_forced or collect_events else None
    )
    schedule_end = int(resumed_state.get("schedule_end_steps", num_steps + a.timesteps))
    provenance = TC.source_manifest(vars(a), dev)
    provenance.update(
        {
            "args": vars(a),
            "policy_decisions_before_run": num_steps,
            "resume_semantics": "full_ppo_update_boundary_env_restarted_queues_discarded",
        }
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n"
    )
    policy_step = torch.compile(model) if a.compile else model
    use_graph = a.cuda_graph and dev.type == "cuda"
    if (a.stratify or a.diverse_minibatch or a.is_subsample > 0 or a.ess_stop > 0) and (
        not use_graph or a.epoch_graph
    ):
        # 只有逐 minibatch 的 CUDA Graph 路徑（GraphedUpdate）用 make_perm 與權重；別的路徑會默默用一般的隨機順序
        raise SystemExit(
            "--stratify / --diverse-minibatch / --is-subsample / --ess-stop 需要 CUDA 上的 --cuda-graph（不能加 --epoch-graph）"
        )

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
    event_fields = (
        (env_halves[0] if a.double_buffer else env).event_fields
        if collect_events
        else ()
    )
    auxiliary = None
    if a.aux_score_coef or a.aux_blind_coef:
        from joker_env.aux_training import JointAuxiliary

        auxiliary = JointAuxiliary(a, model.obs_dim, N_HEADS, event_fields, dev)
    event_history = (
        auxiliary.events
        if auxiliary is not None
        else (
            np.zeros((T, N, len(event_fields)), dtype=np.int64)
            if collect_events
            else None
        )
    )

    f_views = (
        obs_b.view(T * N, -1),
        mask_b.view(T * N, -1),
        act_b.view(T * N, -1),
        logp_b.view(T * N),
        None,
        None,
        val_b.view(T * N),
    )
    adv_store = torch.zeros((T * N,), device=dev)
    ret_store = torch.zeros((T * N,), device=dev)
    gpolicy = (
        GraphedPolicy(
            model,
            N // 2 if a.double_buffer else N,
            a.relevant_heads,
            dev,
            compile_fn=a.compile_policy,
            qmc=a.qmc_sampling,
        )
        if use_graph
        else None
    )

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
        assert (
            T * N
        ) % a.batch_size == 0, "CUDA graph 需要 n_steps*n_envs 為 batch_size 的倍數"
        bufs_ = (
            f_views[0],
            f_views[1],
            f_views[2],
            f_views[3],
            adv_store,
            ret_store,
            f_views[6],
        )
        w_store = None
        if a.is_subsample > 0:
            w_store = torch.ones(T * N, device=dev)
            bufs_ = bufs_ + (w_store,)
        if a.epoch_graph:
            gupdate = GraphedEpoch(
                model,
                opt,
                bufs_,
                a,
                dev,
                n_minibatches=(T * N) // a.batch_size,
                compile_loss=a.compile_update,
                auxiliary=auxiliary,
            )
        else:
            gupdate = GraphedUpdate(
                model,
                opt,
                bufs_,
                a,
                dev,
                compile_loss=a.compile_update,
                auxiliary=auxiliary,
            )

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
        # 0.10 數值安全門禁：拒絕寫出含 NaN/Inf 權重的損毀 checkpoint
        bad = [
            n
            for n, p in model.state_dict().items()
            if (p.is_floating_point() or p.is_complex()) and not torch.isfinite(p).all()
        ]
        if bad:
            raise RuntimeError(
                f"Refusing to save non-finite checkpoint at {num_steps:,} steps (bad params: {bad[:5]})"
            )
        ck = {
            "model": model.state_dict(),
            "optim": opt.state_dict(),
            "reward_norm": rnorm.state_dict(),
            "num_timesteps": num_steps,
            "args": vars(a),
            "reward_config": reward_text,
            "engine_version": engine_version(),
            "layout": layout_fingerprint(),
            "checkpoint_format_version": TC.CHECKPOINT_FORMAT_VERSION,
            "architecture": TC.architecture_config(vars(a)),
            "architecture_fingerprint": TC.architecture_fingerprint(vars(a)),
            "provenance": provenance,
            "training_state": {
                "scaler": scaler.state_dict(),
                "rng": TC.rng_state(),
                "iterations": it,
                "counters": dict(counters),
                "native_transitions": native_steps,
                "schedule_end_steps": schedule_end,
                "resume_semantics": "full_ppo_update_boundary_env_restarted_queues_discarded",
                "auxiliary": auxiliary.stats() if auxiliary is not None else None,
                "extra_optimizers": {
                    name: optimizer.state_dict()
                    for name, optimizer in (
                        ("ppg", aux_opt),
                        ("critic_warmup", warmup_opt),
                    )
                    if optimizer is not None
                },
                "graph_scaler": (
                    {
                        "scale": 1.0 / float(gupdate.inv_scale.item()),
                        "good_steps": gupdate.good_steps,
                    }
                    if gupdate is not None
                    else None
                ),
            },
        }
        tmp = out_dir / "ckpt_tmp.pt"
        torch.save(ck, tmp)
        os.replace(tmp, out_dir / "ckpt_latest.pt")
        if tag:
            torch.save(ck, tmp)
            os.replace(tmp, out_dir / f"ckpt_{tag}.pt")

    def policy_half(o: torch.Tensor, m: torch.Tensor):
        if use_graph:
            # 不複製：呼叫端在下一次 replay 之前就把這些靜態輸出寫進 rollout buffer、並把 packed 搬回 CPU（同一個 stream）
            act_, lp_, v_ = gpolicy(o, m)
            return act_, lp_, v_, gpolicy.packed
        with torch.no_grad():
            dist_, v_ = policy_step(o, m)
            act_ = dist_.sample()
            w_ = model.head_weights(act_, a.relevant_heads)
            return (
                act_,
                (dist_.log_prob_heads(act_) * w_).sum(-1),
                v_,
                pack_actions_torch(act_),
            )

    prof = {"infer": 0.0, "handle": 0.0}
    pin_rew = pin_done = done_next_b = None
    if a.pinned_rollout and dev.type == "cuda":
        pin_rew = torch.zeros((T, N), dtype=torch.float32, pin_memory=True)
        pin_done = torch.zeros((T, N), dtype=torch.float32, pin_memory=True)
        done_next_b = torch.zeros((T, N), device=dev)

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
            if event_history is not None:
                event_history[t, sl[k]] = env_halves[k].events
            halves_state[k] = [to_device(o_, dev), to_device(m_, dev)]
            rew_full[sl[k]] = r_
            dones_full[sl[k]] = term_ | trunc_
            recent.extend(finished_)
            return {i_ + sl[k].start: v for i_, v in term_obs_.items()}

        acts[0] = infer(0, 0)
        fut_a = pool.submit(env_halves[0].step_packed, acts[0][:, 0], acts[0][:, 1])
        for t in range(t_steps):
            # A's next inference is pipelined before B has finished the prior
            # transition. Snapshot done-before only at the complete-step boundary.
            done_b[t] = next_done
            rew_full = np.zeros(N, dtype=np.float32)
            dones_full = np.zeros(N, dtype=bool)
            acts[1] = infer(1, t)  # GPU：B 半邊（與 A 半邊的 Rust 步進重疊）
            tw = time.time()
            res_a = fut_a.result()
            waited += time.time() - tw
            fut_b = pool.submit(env_halves[1].step_packed, acts[1][:, 0], acts[1][:, 1])
            term_obs_all = handle(0, res_a, rew_full, dones_full)
            if t + 1 < t_steps:
                acts[0] = infer(
                    0, t + 1
                )  # GPU：A 半邊下一步（與 B 半邊的 Rust 步進重疊）
            tw = time.time()
            res_b = fut_b.result()
            waited += time.time() - tw
            term_obs_all.update(handle(1, res_b, rew_full, dones_full))
            if t + 1 < t_steps:
                fut_a = pool.submit(
                    env_halves[0].step_packed, acts[0][:, 0], acts[0][:, 1]
                )
            rn = rnorm(
                rew_full, dones_full
            )  # 整個 N 一次正規化（與單緩衝相同的統計順序）
            if term_obs_all:
                idx = list(term_obs_all)
                with torch.no_grad():
                    tv = (
                        model.value(
                            torch.as_tensor(
                                np.stack([term_obs_all[i_] for i_ in idx]), device=dev
                            )
                        )
                        .cpu()
                        .numpy()
                    )
                rn[idx] += a.gamma * tv
            if pin_rew is not None:
                # --pinned-rollout：每一步寫自己那一列的 pinned buffer 再非同步上傳，CPU 不必等 GPU 排隊的工作做完。
                # 每列在整個 rollout 只寫一次，下一次 rollout 之前更新階段已經同步過，所以不會覆寫到還沒傳完的資料
                pin_rew[t].numpy()[:] = rn
                pin_done[t].numpy()[:] = dones_full
                rew_b[t].copy_(pin_rew[t], non_blocking=True)
                done_next_b[t].copy_(pin_done[t], non_blocking=True)
                next_done = done_next_b[t]
            else:
                rew_b[t] = torch.as_tensor(rn, device=dev)
                next_done = torch.as_tensor(dones_full.astype(np.float32), device=dev)
        obs = torch.cat([h[0] for h in halves_state])
        mask = torch.cat([h[1] for h in halves_state])
        return waited

    # ---------------------------------------------------------------- 方法篩選（預設都關）
    stage_col = 3  # scalars[3] = 遊戲階段（完整與緊湊觀測都在第 3 格）
    sil = (
        M.SILBuffer(a.sil_buffer, model.obs_dim, ACTION_MASK_SIZE, N_HEADS, dev)
        if a.sil_coef > 0
        else None
    )
    vf_params = list(model.vf_net.parameters()) + list(model.value_head.parameters())
    aux_opt = (
        torch.optim.Adam(vf_params, lr=a.learning_rate, eps=1e-5)
        if a.ppg_aux_epochs > 0 and not a.shared_trunk
        else None
    )
    if a.critic_warmup_iters > 0 and a.shared_trunk:
        raise SystemExit(
            "--critic-warmup-iters 不支援 --shared-trunk（需要獨立的 vf_net）"
        )
    warmup_opt = (
        torch.optim.Adam(vf_params, lr=max(a.learning_rate, 3e-4), eps=1e-5)
        if a.critic_warmup_iters > 0
        else None
    )
    for name, optimizer in (("ppg", aux_opt), ("critic_warmup", warmup_opt)):
        saved_optimizer = resumed_state.get("extra_optimizers", {}).get(name)
        if optimizer is not None and saved_optimizer is not None:
            optimizer.load_state_dict(match_optimizer_state(optimizer, saved_optimizer))
    if gupdate is not None and resumed_state.get("graph_scaler"):
        graph_scale = resumed_state["graph_scaler"]
        gupdate.scale_value = float(graph_scale["scale"])
        gupdate.inv_scale.fill_(1.0 / gupdate.scale_value)
        gupdate.good_steps = int(graph_scale.get("good_steps", 0))
    # Initialization and graph warmup consume RNG; restore only after they finish.
    TC.restore_rng(resumed_state.get("rng"))

    def make_perm(f_obs_, f_adv_, n_: int) -> torch.Tensor:
        """一個 epoch 的樣本順序：預設隨機；--stratify 依遊戲階段分層；--is-subsample 依 |advantage| 抽一部分並給權重；
        --diverse-minibatch 讓每個 minibatch 的樣本在特徵空間分散（DPP 的便宜替代）"""
        if a.is_subsample > 0:
            idx, w = M.importance_subsample(f_adv_, a.is_subsample)
            w_store.fill_(1.0)
            w_store[idx] = w
            return idx[torch.randperm(idx.numel(), device=dev)]
        if a.stratify:
            return M.stratified_perm(f_obs_[:, stage_col])
        if a.diverse_minibatch:
            return M.diverse_minibatch_perm(f_obs_, a.batch_size)
        return torch.randperm(n_, device=dev)

    def _zero_grads() -> None:
        # CUDA Graph 讀寫的是固定的 .grad 張量：只能就地歸零，不能設成 None
        for p_ in model.parameters():
            if p_.grad is not None:
                p_.grad.zero_()

    def _policy_logp(o, m_, act_):
        dist_, raw_ = model.forward_raw(o, m_)
        w_ = model.head_weights(act_, a.relevant_heads)
        return (dist_.log_prob_heads(act_) * w_).sum(-1), raw_

    def extra_updates(f_obs_, f_mask_, f_act_, f_adv_, f_ret_, f_val_) -> None:
        """PPO 更新之後的額外步驟：Self-Imitation、CEM 菁英複製、PPG 的 value 輔助階段（eager、不錄 graph）"""
        if sil is not None:
            sil.add(f_obs_, f_mask_, f_act_, f_ret_, f_ret_ - f_val_, a.sil_max_add)
            if sil.n >= a.batch_size:
                for _ in range(a.sil_updates):
                    o, m_, act_, r_ = sil.sample(a.batch_size)
                    logp_, raw_ = _policy_logp(o, m_, act_)
                    v_ = model.value_of_raw(raw_)
                    gap = (r_ - v_).clamp_min(0.0)
                    loss = a.sil_coef * (
                        -(logp_ * gap.detach()).mean()
                        + 0.5 * a.sil_vf_coef * (gap**2).mean()
                    )
                    _zero_grads()
                    completed = apply_eager_update(
                        loss, opt, model.parameters(), a.max_grad_norm, scaler
                    )
                    counters[
                        (
                            "extra_updates_completed"
                            if completed
                            else "extra_updates_skipped_nonfinite"
                        )
                    ] += 1
        if a.cem_coef > 0:
            k = max(1, int(a.cem_elite * f_ret_.numel()))
            elite = torch.topk(f_ret_, k).indices
            for s0 in (
                range(0, k - a.batch_size + 1, a.batch_size)
                if k >= a.batch_size
                else [0]
            ):
                e = elite[s0 : s0 + a.batch_size]
                logp_, _ = _policy_logp(f_obs_[e], f_mask_[e], f_act_[e])
                loss = -a.cem_coef * logp_.mean()
                _zero_grads()
                completed = apply_eager_update(
                    loss, opt, model.parameters(), a.max_grad_norm, scaler
                )
                counters[
                    (
                        "extra_updates_completed"
                        if completed
                        else "extra_updates_skipped_nonfinite"
                    )
                ] += 1
        if aux_opt is not None:
            for _ in range(a.ppg_aux_epochs):
                perm_ = torch.randperm(f_obs_.shape[0], device=dev)
                for s0 in range(0, len(perm_) - a.batch_size + 1, a.batch_size):
                    mb_ = perm_[s0 : s0 + a.batch_size]
                    with torch.no_grad():
                        f_ = model.encode(
                            f_obs_[mb_]
                        )  # 輔助階段只訓練 value 網路，encoder 不動
                    raw_ = model._value_raw_from(
                        model._hidden(model.vf_net, f_, f_.is_cuda), f_.is_cuda
                    )
                    loss = model.value_loss(raw_, f_ret_[mb_], f_val_[mb_], 0.0).mean()
                    _zero_grads()
                    completed = apply_eager_update(
                        loss, aux_opt, vf_params, a.max_grad_norm, scaler
                    )
                    counters[
                        (
                            "extra_updates_completed"
                            if completed
                            else "extra_updates_skipped_nonfinite"
                        )
                    ] += 1

    next_save = (num_steps // a.save_interval + 1) * a.save_interval
    t_start = time.time()
    total = a.timesteps
    it = int(resumed_state.get("iterations", 0))
    while num_steps - start_steps < total and not stop["flag"]:
        it += 1
        ent_coef = entropy_coef(num_steps, 0, schedule_end, a.ent_coef, a.ent_final)
        if a.lr_schedule == "cosine":
            lr_final = a.lr_final if a.lr_final is not None else a.learning_rate * 0.1
            cur_lr = entropy_coef(num_steps, 0, schedule_end, a.learning_rate, lr_final)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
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
                if event_history is not None:
                    event_history[t] = env.events
                env_time += time.time() - te
                dones = term | trunc
                rn = rnorm(r, dones)
                if term_obs:
                    idx = list(term_obs)
                    with torch.no_grad():
                        tv = (
                            model.value(
                                torch.as_tensor(
                                    np.stack([term_obs[i] for i in idx]), device=dev
                                )
                            )
                            .cpu()
                            .numpy()
                        )
                    rn[idx] += a.gamma * tv
                rew_b[t] = torch.as_tensor(rn, device=dev)
                next_done = torch.as_tensor(dones.astype(np.float32), device=dev)
                obs = to_device(o, dev)
                mask = to_device(m, dev)
                recent.extend(finished)
        num_steps += T * N
        if event_history is not None:
            native_steps = (native_steps or 0) + int(
                event_history[:, :, event_fields.index("native_transitions")].sum()
            )
        elif native_steps is not None:
            native_steps += T * N
        t1 = time.time()
        if auxiliary is not None:
            auxiliary.prepare_rollout(obs_b, act_b, it)
        t_aux = time.time()
        # -------------------------------------------------------- GAE
        if ggae is not None:
            adv, ret = ggae(obs, next_done)
            if not ggae_checked:  # 第一輪自我檢查：graph 版 GAE 與 eager 逐位元相同
                adv_e, ret_e = gae(obs, next_done)
                assert torch.equal(adv, adv_e) and torch.equal(
                    ret, ret_e
                ), "graphed GAE != eager GAE"
                ggae_checked = True
        else:
            adv, ret = gae(obs, next_done)
        if a.timing and dev.type == "cuda":
            torch.cuda.synchronize()
        t_gae = time.time()
        # -------------------------------------------------------- update
        B = T * N
        f_obs, f_mask, f_act = obs_b.view(B, -1), mask_b.view(B, -1), act_b.view(B, -1)
        f_logp, f_adv, f_ret, f_val = (
            logp_b.view(B),
            adv.view(B),
            ret.view(B),
            val_b.view(B),
        )

        def eager_update():
            nonlocal_early = [False]
            acc = torch.zeros(
                5, device=dev
            )  # pg, vf, ent, kl, clipfrac（留在 GPU，epoch 結束才同步）
            n_mb = 0
            for _epoch in range(a.n_epochs):
                perm = torch.randperm(B, device=dev)
                for s in range(0, B, a.batch_size):
                    mb = perm[s : s + a.batch_size]
                    if auxiliary is not None:
                        auxiliary.prepare_minibatch(it)
                        dist, raw_v, features = model.forward_raw_features(
                            f_obs[mb], f_mask[mb]
                        )
                        v = model.value_of_raw(raw_v)
                    elif model.value_mode == "mse":
                        dist, v = model(f_obs[mb], f_mask[mb])
                    else:
                        dist, raw_v = model.forward_raw(f_obs[mb], f_mask[mb])
                    w = model.head_weights(f_act[mb], a.relevant_heads)
                    new_logp = (dist.log_prob_heads(f_act[mb]) * w).sum(-1)
                    ent = (dist.entropy_heads() * w).sum(-1).mean()
                    log_ratio = new_logp - f_logp[mb]
                    ratio = log_ratio.exp()
                    madv = f_adv[mb]
                    if a.normalize_advantage and len(mb) > 1:
                        madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                    pg = torch.max(
                        -madv * ratio,
                        -madv * ratio.clamp(1 - a.clip_range, 1 + a.clip_range),
                    ).mean()
                    if model.value_mode == "mse":
                        if a.clip_range_vf > 0:
                            v = f_val[mb] + (v - f_val[mb]).clamp(
                                -a.clip_range_vf, a.clip_range_vf
                            )
                        vf = ((f_ret[mb] - v) ** 2).mean()
                    else:
                        vf = model.value_loss(
                            raw_v, f_ret[mb], f_val[mb], a.clip_range_vf
                        ).mean()
                    loss = pg + a.vf_coef * vf - ent_coef * ent
                    primary_loss = loss
                    if auxiliary is not None:
                        loss = loss + auxiliary.loss(model, features, f_act[mb], mb)
                    kl_t = ((ratio.detach() - 1) - log_ratio.detach()).mean()
                    # SB3 語義：approx_kl > 1.5·target_kl 時，在 backward 之前停止
                    if a.target_kl > 0 and (
                        a.kl_check_every <= 1 or n_mb % a.kl_check_every == 0
                    ):
                        if kl_t.item() > 1.5 * a.target_kl:
                            nonlocal_early[0] = True
                            counters["ppo_kl_stops"] += 1
                            break
                    opt.zero_grad(set_to_none=True)
                    attempts = (
                        counters["ppo_updates_completed"]
                        + counters["ppo_updates_skipped_nonfinite"]
                    )
                    if (
                        auxiliary is not None
                        and a.aux_diagnostics_interval
                        and attempts % a.aux_diagnostics_interval == 0
                    ):
                        from joker_env.gradient_diagnostics import diagnose_gradients

                        auxiliary.last_gradient_diagnostics = diagnose_gradients(
                            model, primary_loss, auxiliary.loss_components
                        )
                    if not apply_eager_update(
                        loss, opt, model.parameters(), a.max_grad_norm, scaler
                    ):
                        counters["ppo_updates_skipped_nonfinite"] += 1
                        continue
                    counters["ppo_updates_completed"] += 1
                    acc += torch.stack(
                        [
                            pg.detach(),
                            vf.detach(),
                            ent.detach(),
                            kl_t,
                            ((ratio.detach() - 1).abs() > a.clip_range).float().mean(),
                        ]
                    )
                    n_mb += 1
                if nonlocal_early[0]:
                    break
            accv = (acc / max(1, n_mb)).tolist()
            stats = {
                "pg": accv[0],
                "vf": accv[1],
                "ent": accv[2],
                "kl": accv[3],
                "clipfrac": accv[4],
                "n": 1,
            }
            stats["early"] = nonlocal_early[0]
            return stats

        if (
            model.popart is not None
        ):  # PopArt：先更新 return 的均值 / 標準差，並同步縮放 value head（輸出不變）
            model.popart.update(f_ret, model.value_head)
        if warmup_opt is not None and it <= a.critic_warmup_iters:
            vf_sum, vf_n = 0.0, 0
            for _epoch in range(a.n_epochs):
                perm_ = torch.randperm(B, device=dev)
                for s0 in range(0, B - a.batch_size + 1, a.batch_size):
                    mb_ = perm_[s0 : s0 + a.batch_size]
                    with torch.no_grad():
                        f_ = model.encode(f_obs[mb_])
                    raw_ = model._value_raw_from(
                        model._hidden(model.vf_net, f_, f_.is_cuda), f_.is_cuda
                    )
                    loss_v = model.value_loss(raw_, f_ret[mb_], f_val[mb_], 0.0).mean()
                    _zero_grads()
                    if not apply_eager_update(
                        loss_v, warmup_opt, vf_params, a.max_grad_norm, scaler
                    ):
                        counters["critic_updates_skipped_nonfinite"] += 1
                        continue
                    counters["critic_updates"] += 1
                    vf_sum += float(loss_v.detach())
                    vf_n += 1
            stats = {
                "pg": 0.0,
                "vf": vf_sum / max(1, vf_n),
                "ent": 0.0,
                "kl": 0.0,
                "clipfrac": 0.0,
                "n": 1,
            }
            early = False
        elif gupdate is not None:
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
                    stopped, vals, n_ok = gupdate.run_epoch(
                        torch.randperm(B, device=dev)
                    )
                    if stopped:
                        early = True
                        break
                # acc 是 [kl, pg, vf, ent, clipfrac] 的累加
                sums = np.array([vals[1], vals[2], vals[3], vals[0], vals[4]])
                n_mb = int(round(n_ok))
                counters["ppo_updates_completed"] += n_mb
                counters["ppo_updates_skipped_nonfinite"] += gupdate.last_counts[
                    "nonfinite"
                ]
                counters["ppo_kl_stops"] += int(early)
            for _epoch in range(0 if isinstance(gupdate, GraphedEpoch) else a.n_epochs):
                perm = make_perm(f_obs, f_adv, B)
                for s_ in range(0, len(perm) - a.batch_size + 1, a.batch_size):
                    if auxiliary is not None:
                        auxiliary.prepare_minibatch(it)
                    status, mb_out = gupdate.step(perm[s_ : s_ + a.batch_size])
                    if status == "early":
                        early = True
                        counters["ppo_kl_stops"] += 1
                        break
                    if status == "skip":
                        counters["ppo_updates_skipped_nonfinite"] += 1
                    if status == "ok":
                        counters["ppo_updates_completed"] += 1
                        sums += np.array(
                            [mb_out[1], mb_out[2], mb_out[3], mb_out[0], mb_out[4]]
                        )
                        n_mb += 1
                if early:
                    break
            accv = (sums / max(1, n_mb)).tolist()
            stats = {
                "pg": accv[0],
                "vf": accv[1],
                "ent": accv[2],
                "kl": accv[3],
                "clipfrac": accv[4],
                "n": 1,
            }
        else:
            stats = eager_update()
            early = stats.pop("early")
        if not (warmup_opt is not None and it <= a.critic_warmup_iters):
            extra_updates(f_obs, f_mask, f_act, f_adv, f_ret, f_val)
        t2 = time.time()
        n = max(1, stats["n"])
        fps = int((num_steps - start_steps) / (time.time() - t_start))
        ante = np.mean([e["ante"] for e in recent]) if recent else 0.0
        win = np.mean([e["win"] for e in recent]) if recent else 0.0
        epret = np.mean([e["ret"] for e in recent]) if recent else 0.0
        metrics = {
            "iteration": it,
            "policy_decisions": num_steps,
            "native_transitions": native_steps,
            **counters,
            "rollout_s": t1 - t0,
            "aux_prepare_s": t_aux - t1,
            "update_s": t2 - t1,
            "decision_sps": (T * N) / max(t2 - t0, 1e-9),
            "run_elapsed_s": t2 - process_started,
            "train_mean_ante": float(ante),
            "train_win_rate": float(win),
            "kl": stats["kl"] / n,
            "auxiliary": auxiliary.stats() if auxiliary is not None else None,
        }
        with (out_dir / "metrics.jsonl").open("a") as metrics_file:
            metrics_file.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(
            f"it {it} | {num_steps:,} steps | FPS {fps:,} | rollout {1e3 * (t1 - t0):.1f}ms (env {1e3 * env_time:.1f}ms) "
            f"update {1e3 * (t2 - t1):.1f}ms{f' (gae {1e3 * (t_gae - t1):.1f}ms; rollout infer {1e3 * prof["infer"]:.1f}ms handle {1e3 * prof["handle"]:.1f}ms)' if a.timing else ''} | ante {ante:.2f} win {win:.3f} ret {epret:.2f} | "
            f"ent {stats['ent'] / n:.2f} kl {stats['kl'] / n:.4f}{' (early stop)' if early else ''}",
            flush=True,
        )
        if writer is not None:
            for k, v_ in {
                "time/fps": fps,
                "game/final_ante_mean": ante,
                "game/win_rate": win,
                "rollout/ep_rew_mean": epret,
                "train/policy_loss": stats["pg"] / n,
                "train/value_loss": stats["vf"] / n,
                "train/entropy": stats["ent"] / n,
                "train/approx_kl": stats["kl"] / n,
                "train/clip_fraction": stats["clipfrac"] / n,
                "train/ent_coef": ent_coef,
                "time/rollout_s": t1 - t0,
                "time/env_s": env_time,
                "time/update_s": t2 - t1,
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
    check_engine_compatible(ck, f"eval {a.eval}")
    compact = bool(ck["args"].get("compact_obs", False))
    model = ActorCritic.from_checkpoint_args(ck["args"], compact).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    deck = a.deck or ck["args"].get("deck") or "red"  # 預設：用訓練時的牌組與難度
    stake = a.stake or ck["args"].get("stake") or "white"
    env = make_env(
        "pyo3" if compact else a.backend,
        a.port,
        a.n_envs,
        a.seed or 12345,
        compact=compact,
        deck=deck,
        stake=stake,
        endless=bool(a.endless or ck["args"].get("endless", False)),
        smart_tarot=bool(a.smart_tarot or ck["args"].get("smart_tarot", False)),
        auto_forced=bool(a.auto_forced or ck["args"].get("auto_forced", False)),
    )
    if ck["args"].get("disable_action_types"):
        env.disable_types = sorted(set(ck["args"]["disable_action_types"]))
    obs, mask = env.reset()

    def step_fn(obs, mask):
        with torch.no_grad():
            dist, _ = model(
                torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev)
            )
            act = (dist.sample() if a.stochastic else dist.mode()).cpu().numpy()
        obs, mask, _, _, _, finished, _ = env.step(act)
        return obs, mask, finished

    results = collect_episodes(step_fn, obs, mask, a.episodes, a.n_envs)
    antes = [r["ante"] for r in results]
    summary = {
        "checkpoint": a.eval,
        "engine_version": engine_version(),
        "checkpoint_engine_version": ck.get("engine_version", "unknown"),
        "num_timesteps": ck["num_timesteps"],
        "deck": deck,
        "stake": stake,
        "episodes": len(results),
        "win_rate": float(np.mean([r["win"] for r in results])),
        "mean_ante": float(np.mean(antes)),
        "ante_hist": {
            int(k): int(v) for k, v in zip(*np.unique(antes, return_counts=True))
        },
        "mean_len": float(np.mean([r["len"] for r in results])),
        "step_limit_truncations": int(sum(r["truncated"] for r in results)),
    }
    print(summary, flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--backend",
        choices=["auto", "pyo3", "pyo3-pyreward", "grpc"],
        default="auto",
        help="環境後端：pyo3（同行程 + Rust 獎勵，最快）、pyo3-pyreward（同行程 + Python 獎勵）、grpc",
    )
    p.add_argument(
        "--rayon-threads",
        type=int,
        default=0,
        help="Rust 平行執行緒數（0 = rayon 預設）",
    )
    p.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="PyTorch CPU 執行緒數（避免與 rayon 搶核心）",
    )
    p.add_argument(
        "--port", type=int, default=int(os.environ.get("JOKER_BASE_PORT", "50051"))
    )
    p.add_argument("--out", default="runs/fast")
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-weights",
        default=None,
        help="只載入模型權重（.pt 或 .safetensors），以新的 optimizer 與 reward_norm 從 step 0 開始微調",
    )
    p.add_argument(
        "--critic-warmup-iters",
        type=int,
        default=0,
        help="前 N 輪只更新 critic（vf_net + value_head）以適應新獎勵尺度，不更新 policy（需要非 shared_trunk）",
    )
    p.add_argument(
        "--deck",
        default=None,
        help="起始牌組名稱（red、blue、...；standard 等於 red）；訓練預設 red，評估預設沿用 checkpoint 的設定",
    )
    p.add_argument(
        "--stake",
        default=None,
        help="難度名稱（white、red、green、black、blue、purple、orange、gold）；訓練預設 white",
    )
    p.add_argument(
        "--disable-action-types",
        type=int,
        nargs="*",
        default=[],
        help="消融：從遮罩拿掉這些動作類型（例如 17 = 0.6 的 PLAY_BEST）；存進 checkpoint，評估照用",
    )
    p.add_argument(
        "--endless",
        action="store_true",
        help="0.9：開啟無盡模式（Ante 8 之後繼續打至 Ante 38/39 naneinf）",
    )
    p.add_argument(
        "--smart-tarot",
        action="store_true",
        help="0.9/0.10：無選牌時自動為手牌目標型 Tarot/Spectral 挑最佳目標，並於進盲注/棄牌/離店自動合法切換 Blueprint/Brainstorm",
    )
    p.add_argument(
        "--auto-forced",
        action="store_true",
        help="自動推進唯一合法強制動作（PostBlind CASH_OUT、不可重抽 Boss SELECT_BLIND）；實際轉移數可用 --record-events 記錄",
    )
    p.add_argument(
        "--hazard-coef",
        type=float,
        default=0.0,
        help="0.10：離散時間存活風險輔助頭係數（右設限 Ante 1..8 BCE 損失；0 = 關）",
    )
    p.add_argument(
        "--reward-config",
        default=None,
        help="獎勵設定 JSON（configs/reward/*.json）；不給 = 預設（與舊版逐位元相同）",
    )
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--n-epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default="constant",
        help="學習率排程：constant（預設）或 cosine（退火至 --lr-final）",
    )
    p.add_argument(
        "--lr-final",
        type=float,
        default=None,
        help="cosine 排程的最終學習率（預設為 learning_rate * 0.1）",
    )
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--clip-range-vf", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.06)
    p.add_argument("--ent-final", type=float, default=0.025)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument(
        "--normalize-advantage", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--net-arch", type=int, nargs="+", default=[512, 512, 256])
    p.add_argument(
        "--shared-trunk",
        action="store_true",
        help="policy 與 value 共用同一個 MLP（實驗選項；預設是兩個獨立的 MLP，與 SB3 相同）",
    )
    p.add_argument(
        "--relevant-heads",
        action="store_true",
        help="只把被 action_type 使用的動作頭計入 log-prob/entropy（降低無關頭的梯度雜訊；預設關閉以對齊 SB3）",
    )
    p.add_argument("--compile", action="store_true", help="torch.compile 推論路徑")
    p.add_argument(
        "--compact-obs",
        action="store_true",
        help=f"緊湊觀測（one-hot → ID，{COMPACT_OBS_SIZE} 維；GPU 端重建特徵）",
    )
    p.add_argument(
        "--zero-copy",
        action="store_true",
        help="Rust 直接寫入 pinned memory + 非同步 H2D（pyo3 後端）",
    )
    p.add_argument(
        "--double-buffer",
        action="store_true",
        help="CPU/GPU 雙緩衝：兩半環境交錯，GPU 推論與 Rust 步進重疊（需要 pyo3 後端）",
    )
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="推論與 PPO 更新錄成 CUDA Graph（需要 CUDA）",
    )
    p.add_argument(
        "--compile-policy",
        action="store_true",
        help="用 Inductor 融合 rollout 推論的確定性部分（需 --cuda-graph；Gumbel 雜訊仍為 eager）",
    )
    p.add_argument(
        "--dynamic-loss-scale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="FP16 動態 loss scale（GradScaler 語義：init 2^16、連續 2000 步有限就 ×2）",
    )
    p.add_argument(
        "--timing",
        action="store_true",
        help="在 GAE 後同步一次，log 中顯示 GAE 耗時（診斷用）",
    )
    p.add_argument(
        "--align-dims",
        type=int,
        default=0,
        help="編碼器輸出補零到這個數的倍數（例如 64），輸出頭補到 8 的倍數；網路函數不變（Tensor Core 形狀）",
    )
    p.add_argument(
        "--pinned-rollout",
        action="store_true",
        help="rollout 的 reward / done 經由預先配置的 pinned buffer 非同步上傳（只影響 --double-buffer）",
    )
    # 試過 --cache-static（每輪一次算好 dense + one-hot、minibatch 只查 embedding，輸出逐位元相同）：
    # T4 上 12M 步 121.2k SPS，對照 122.5–124.5k，沒有更快，已移除（docs/RESEARCH_LOG.md 第 3 節）
    # ---- 方法篩選（docs/RESEARCH_LOG.md）：全部預設關閉，關閉時與原本完全相同
    p.add_argument("--activation", choices=["tanh", "relu", "silu"], default="tanh")
    p.add_argument(
        "--value-mode",
        choices=["mse", "huber", "symlog", "hlgauss", "popart"],
        default="mse",
    )
    p.add_argument("--reward-norm", choices=["welford", "quantile"], default="welford")
    p.add_argument(
        "--embed-small",
        action="store_true",
        help="embedding 縮小：joker 16、消耗品 8、voucher 4",
    )
    p.add_argument(
        "--deep-sets",
        action="store_true",
        help="商店 / 卡包 / Joker / 手牌 / 消耗品每格共用一個小網路並加總",
    )
    p.add_argument(
        "--entity-attention",
        action="store_true",
        help="2 層 Pre-LN Self-Attention 跨實體編碼（全域 [CTX] + Joker/商店/卡包/手牌/消耗品，與 --deep-sets 互斥）",
    )
    p.add_argument(
        "--ess-stop",
        type=float,
        default=0.0,
        help="minibatch 的 Kish ESS 比例低於此值就停止本輪更新",
    )
    p.add_argument(
        "--stratify", action="store_true", help="minibatch 依遊戲階段分層抽樣"
    )
    p.add_argument(
        "--diverse-minibatch",
        action="store_true",
        help="minibatch 在特徵空間分散（DPP 的便宜替代）",
    )
    p.add_argument(
        "--is-subsample",
        type=float,
        default=0.0,
        help="每個 epoch 依 |advantage| 抽這個比例並加反機率權重",
    )
    p.add_argument(
        "--qmc-sampling", action="store_true", help="rollout 的 Gumbel 雜訊用 Sobol 點"
    )
    p.add_argument(
        "--sil-coef",
        type=float,
        default=0.0,
        help="Self-Imitation Learning 的係數（0 = 關）",
    )
    p.add_argument("--sil-vf-coef", type=float, default=0.01)
    p.add_argument("--sil-buffer", type=int, default=131072)
    p.add_argument("--sil-max-add", type=int, default=4096)
    p.add_argument("--sil-updates", type=int, default=2)
    p.add_argument(
        "--cem-coef",
        type=float,
        default=0.0,
        help="CEM 式菁英複製：對 return 最高的樣本做行為複製（0 = 關）",
    )
    p.add_argument("--cem-elite", type=float, default=0.1)
    p.add_argument(
        "--ppg-aux-epochs",
        type=int,
        default=0,
        help="PPG：每輪多做幾個只訓練 value 的 epoch",
    )
    p.add_argument(
        "--start-mode",
        choices=["fresh", "archive", "plr", "reuse"],
        default="fresh",
        help="新局起點：archive = Go-Explore 存檔重開、plr = 優先重玩開局種子、reuse = 每個種子用多次（CRN）",
    )
    p.add_argument("--archive-store-p", type=float, default=0.05)
    p.add_argument("--archive-restart-p", type=float, default=0.5)
    p.add_argument("--archive-min-ante", type=int, default=3)
    p.add_argument(
        "--archive-by-level",
        action="store_true",
        help="依 Ante 分桶、均勻挑一層再重開（多層分裂）",
    )
    p.add_argument("--plr-rho", type=float, default=0.5)
    p.add_argument("--seed-reuse", type=int, default=2)
    p.add_argument(
        "--epoch-graph",
        action="store_true",
        help="整個 epoch（含 optimizer step）錄成一個 CUDA Graph，每 epoch 只同步一次（需 --cuda-graph）",
    )
    p.add_argument(
        "--compile-update",
        action="store_true",
        help="以 Inductor 融合更新的 loss 區塊（encoder→MLP→分佈→PPO loss），再錄進 CUDA Graph",
    )
    p.add_argument(
        "--amp",
        action="store_true",
        help="MLP mixed precision; logits/mask/loss retain FP32",
    )
    p.add_argument(
        "--encoder-amp",
        action="store_true",
        help="Also autocast encoder projections/attention (requires --amp)",
    )
    p.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument(
        "--entity-mask",
        action="store_true",
        help="Presence-aware attention and masked pooling; experimental",
    )
    p.add_argument(
        "--entity-hand-pool",
        action="store_true",
        help="Pool hand tokens inside attention; requires entity mask",
    )
    p.add_argument(
        "--entity-cross",
        action="store_true",
        help="Use inventory context as attention keys/values; experimental",
    )
    p.add_argument(
        "--entity-direct",
        action="store_true",
        help="Build entity groups directly instead of a flat gather",
    )
    p.add_argument(
        "--pointer-head",
        action="store_true",
        help="Entity-aligned buy/sell/pick/use heads; requires entity mask",
    )
    p.add_argument(
        "--record-events",
        action="store_true",
        help="Record versioned native decision telemetry and step counts",
    )
    p.add_argument(
        "--aux-score-coef",
        type=float,
        default=0.0,
        help="Joint symlog hand-score loss; 0 disables",
    )
    p.add_argument(
        "--aux-blind-coef",
        type=float,
        default=0.0,
        help="Joint delayed Blind outcome loss; 0 disables",
    )
    p.add_argument(
        "--aux-batch-size",
        type=int,
        default=256,
        help="Fixed delayed auxiliary batch size per PPO update",
    )
    p.add_argument("--aux-max-pending", type=int, default=32768)
    p.add_argument("--aux-max-ready", type=int, default=32768)
    p.add_argument(
        "--aux-max-age",
        type=int,
        default=8,
        help="Maximum behavior-policy age, measured in rollout updates",
    )
    p.add_argument(
        "--aux-diagnostics-interval",
        type=int,
        default=0,
        help="Eager-only weighted encoder gradient norms/ratios/cosines every N update attempts; 0 disables",
    )
    p.add_argument(
        "--kl-check-every",
        type=int,
        default=1,
        help="每幾個 minibatch 做一次 target_kl 檢查（1 = 與 SB3 相同，每個都檢查，需一次 GPU 同步）",
    )
    p.add_argument("--save-interval", type=int, default=1_048_576)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval", default=None, help="評估模式：checkpoint 路徑")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--stochastic", action="store_true")
    a = p.parse_args()
    if a.rayon_threads > 0:
        os.environ["RAYON_NUM_THREADS"] = str(
            a.rayon_threads
        )  # 必須在 joker_core 第一次使用 rayon 前設定
    torch.set_num_threads(a.torch_threads)
    if a.eval:
        evaluate(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
