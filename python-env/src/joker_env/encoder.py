"""依觀測版面（obs_schema.SCHEMA）建的特徵編碼器，完整觀測與緊湊觀測輸出完全相同。

- dense 欄位照抄。
- id 欄位先還原成 id（0 = 沒有）：大詞彙（Joker、消耗品、Voucher）查共用的 embedding（同一詞彙的所有槽位共用，
  槽位順序由輸出位置保留），小詞彙（點數、花色、牌型、Boss…）展開成 one-hot。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from joker_env.obs_layout import COMPACT_OFFSETS, FIELD_OFFSETS
from joker_env.obs_schema import COMPACT_SIZE, FULL_SIZE, SCHEMA

# 用 embedding 的詞彙與維度；其他 id 欄位展開成 one-hot
EMBED_DIMS: Dict[str, int] = {"joker": 32, "consumable": 16, "voucher": 8}


class SchemaEncoder(nn.Module):
    def __init__(self, compact: bool = False, embed_dims: Dict[str, int] | None = None, align: int = 0):
        super().__init__()
        self.compact = compact
        self.in_dim = COMPACT_SIZE if compact else FULL_SIZE
        dims = dict(EMBED_DIMS if embed_dims is None else embed_dims)
        dense_idx: List[int] = []
        # 詞彙 → 欄位清單（完整觀測的起點、緊湊觀測的位置）
        vocab_fields: Dict[str, List[int]] = {}
        vocab_width: Dict[str, int] = {}
        for name, kind, width, vocab in SCHEMA:
            if kind == "dense":
                start = COMPACT_OFFSETS[name][0] if compact else FIELD_OFFSETS[name][0]
                dense_idx.extend(range(start, start + width))
            else:
                assert vocab_width.setdefault(vocab, width) == width, vocab
                pos = COMPACT_OFFSETS[name][0] if compact else FIELD_OFFSETS[name][0]
                vocab_fields.setdefault(vocab, []).append(pos)
        self.register_buffer("dense_idx", torch.as_tensor(dense_idx, dtype=torch.long), persistent=False)
        self.vocabs = list(vocab_fields)
        self.widths = [vocab_width[v] for v in self.vocabs]
        self.emb = nn.ModuleDict()
        out = len(dense_idx)
        for v in self.vocabs:
            pos = torch.as_tensor(vocab_fields[v], dtype=torch.long)
            if compact:
                self.register_buffer(f"pos_{v}", pos, persistent=False)
            else:  # (欄位數, 寬度)：每個 one-hot 的全部位置
                grid = pos.unsqueeze(1) + torch.arange(vocab_width[v]).unsqueeze(0)
                self.register_buffer(f"pos_{v}", grid, persistent=False)
            n = len(vocab_fields[v])
            if v in dims:
                self.emb[v] = nn.Embedding(vocab_width[v] + 1, dims[v], padding_idx=0)
                out += n * dims[v]
            else:
                out += n * vocab_width[v]
        # 輸出依序：dense、各詞彙（one-hot 或 embedding）；記下哪些段落是靜態的，assemble() 照這個順序拼回
        order: List[Tuple[str, str, int]] = [("static", "", len(dense_idx))]
        for v, w in zip(self.vocabs, self.widths):
            n = len(vocab_fields[v])
            order.append(("emb", v, n) if v in dims else ("static", v, n * w))
        merged: List[Tuple[str, str, int]] = []
        for kind, v, n in order:  # 相鄰的靜態段落合併成一段（split() 也是連續拼的）
            if kind == "static" and merged and merged[-1][0] == "static":
                merged[-1] = ("static", "", merged[-1][2] + n)
            else:
                merged.append((kind, v, n))
        self._order = merged
        self.static_dim = sum(n for kind, _, n in merged if kind == "static")
        # 對齊（--align-dims）：輸出補零到 align 的倍數，讓第一層 GEMM 的 K 符合 Tensor Core 的形狀要求
        self.pad = (-out) % align if align else 0
        self.out_dim = out + self.pad

    def ids(self, x: torch.Tensor, v: str, width: int) -> torch.Tensor:
        """(B, 欄位數) 的 id（0 = 沒有）"""
        pos = getattr(self, f"pos_{v}")
        if self.compact:
            return x[:, pos].round().long().clamp_(0, width)
        oh = x[:, pos]  # (B, n, width)
        return (oh.argmax(-1) + 1) * (oh.sum(-1) > 0.5).long()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x[:, self.dense_idx]]
        for v, w in zip(self.vocabs, self.widths):
            ids = self.ids(x, v, w)
            if v in self.emb:
                parts.append(self.emb[v](ids).flatten(1))
            else:
                parts.append(nn.functional.one_hot(ids, w + 1)[..., 1:].to(x.dtype).flatten(1))
        if self.pad:
            parts.append(x.new_zeros(x.shape[0], self.pad))
        return torch.cat(parts, 1)

    # ------------------------------------------------------------------
    # 靜態特徵快取（--cache-static）：PPO 更新的 3 個 epoch × 每個 minibatch 都會對同一批觀測重算
    # dense 與 one-hot（沒有參數、不需要梯度）。split() 每輪只算一次，存成 static（dense + one-hot，
    # 照輸出順序排好）與 embedding 要查的 id；assemble() 只查 embedding 再依原本順序拼回。
    # forward(x) == assemble(*split(x))，逐位元相同（static 存 FP16 時，只要第一層在 FP16 autocast 下算也相同）。
    # ------------------------------------------------------------------
    def split(self, x: torch.Tensor, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        static = [x[:, self.dense_idx]]
        ids_all = []
        for v, w in zip(self.vocabs, self.widths):
            ids = self.ids(x, v, w)
            if v in self.emb:
                ids_all.append(ids)
            else:
                static.append(nn.functional.one_hot(ids, w + 1)[..., 1:].to(x.dtype).flatten(1))
        ids_cat = torch.cat(ids_all, 1) if ids_all else x.new_zeros(x.shape[0], 0, dtype=torch.long)
        return torch.cat(static, 1).to(dtype), ids_cat

    def assemble(self, static: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        static = static.float()
        parts = []
        s = i = 0
        for kind, v, n in self._order:
            if kind == "static":
                parts.append(static[:, s : s + n])
                s += n
            else:
                parts.append(self.emb[v](ids[:, i : i + n]).flatten(1))
                i += n
        if self.pad:
            parts.append(static.new_zeros(static.shape[0], self.pad))
        return torch.cat(parts, 1)
