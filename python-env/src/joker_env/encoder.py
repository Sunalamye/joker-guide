"""依觀測版面（obs_schema.SCHEMA）建的特徵編碼器，完整觀測與緊湊觀測輸出完全相同。

- dense 欄位照抄。
- id 欄位先還原成 id（0 = 沒有）：大詞彙（Joker、消耗品、Voucher）查共用的 embedding（同一詞彙的所有槽位共用，
  槽位順序由輸出位置保留），小詞彙（點數、花色、牌型、Boss…）展開成 one-hot。
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from joker_env.obs_layout import COMPACT_OFFSETS, FIELD_OFFSETS
from joker_env.obs_schema import COMPACT_SIZE, FULL_SIZE, SCHEMA

# 用 embedding 的詞彙與維度；其他 id 欄位展開成 one-hot
EMBED_DIMS: Dict[str, int] = {"joker": 32, "consumable": 16, "voucher": 8}
# --embed-small（方法篩選：縮小 embedding）
EMBED_DIMS_SMALL: Dict[str, int] = {"joker": 16, "consumable": 8, "voucher": 4}
# --deep-sets（方法篩選）：這些有槽位的組，每格先過一個共用的小網路（Deep Sets 的 phi），保留槽位順序（動作頭要用），
# 再加上各格的總和（Deep Sets 的 pooling）。值是每格壓成幾維
DEEP_SETS_GROUPS: Dict[str, int] = {"pack": 16, "shop": 16, "joker": 16, "hand": 16, "consumable": 8}


def _group_of(name: str):
    import re

    head = name.split(".")[0]
    m = re.fullmatch(r"([a-z_]+?)(\d+)", head)
    return (m.group(1), int(m.group(2))) if m else (head, None)


class SchemaEncoder(nn.Module):
    def __init__(self, compact: bool = False, embed_dims: Dict[str, int] | None = None, align: int = 0,
                 deep_sets: bool = False):
        super().__init__()
        self.compact = compact
        self.in_dim = COMPACT_SIZE if compact else FULL_SIZE
        dims = dict(EMBED_DIMS if embed_dims is None else embed_dims)
        dense_idx: List[int] = []
        # 詞彙 → 欄位清單（完整觀測的起點、緊湊觀測的位置）
        vocab_fields: Dict[str, List[int]] = {}
        vocab_names: Dict[str, List[str]] = {}
        vocab_width: Dict[str, int] = {}
        col_field: List[str] = []  # 輸出的每一欄來自哪個欄位（Deep Sets 用）
        for name, kind, width, vocab in SCHEMA:
            if kind == "dense":
                start = COMPACT_OFFSETS[name][0] if compact else FIELD_OFFSETS[name][0]
                dense_idx.extend(range(start, start + width))
                col_field.extend([name] * width)
            else:
                assert vocab_width.setdefault(vocab, width) == width, vocab
                pos = COMPACT_OFFSETS[name][0] if compact else FIELD_OFFSETS[name][0]
                vocab_fields.setdefault(vocab, []).append(pos)
                vocab_names.setdefault(vocab, []).append(name)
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
            per = dims[v] if v in dims else vocab_width[v]
            for fname in vocab_names[v]:
                col_field.extend([fname] * per)
            if v in dims:
                self.emb[v] = nn.Embedding(vocab_width[v] + 1, dims[v], padding_idx=0)
                out += n * dims[v]
            else:
                out += n * vocab_width[v]
        assert len(col_field) == out
        self.deep_sets = deep_sets
        if deep_sets:
            # 每組每格的欄位位置（同一組各格的欄位結構相同，順序依欄位名稱在輸出中的位置）
            slots: Dict[str, Dict[int, List[int]]] = {}
            for j, fname in enumerate(col_field):
                g, k = _group_of(fname)
                if g in DEEP_SETS_GROUPS and k is not None:
                    slots.setdefault(g, {}).setdefault(k, []).append(j)
            in_set = set()
            self.set_groups = []
            self.phi = nn.ModuleDict()
            new_out = 0
            for g, per_slot in slots.items():
                grid = torch.as_tensor([per_slot[k] for k in sorted(per_slot)], dtype=torch.long)  # (S, F)
                self.register_buffer(f"set_{g}", grid, persistent=False)
                d = DEEP_SETS_GROUPS[g]
                self.phi[g] = nn.Sequential(nn.Linear(grid.shape[1], d), nn.ReLU())
                self.set_groups.append(g)
                in_set.update(grid.flatten().tolist())
                new_out += grid.shape[0] * d + d  # 每格（保留順序）+ 總和
            keep = [j for j in range(out) if j not in in_set]
            self.register_buffer("keep_idx", torch.as_tensor(keep, dtype=torch.long), persistent=False)
            out = len(keep) + new_out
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
        if self.deep_sets:
            flat = torch.cat(parts, 1)
            parts = [flat[:, self.keep_idx]]
            for g in self.set_groups:
                grid = getattr(self, f"set_{g}")
                h = self.phi[g](flat[:, grid])  # (B, S, d)：每格同一個 phi
                parts += [h.flatten(1), h.sum(1)]
        if self.pad:
            parts.append(x.new_zeros(x.shape[0], self.pad))
        return torch.cat(parts, 1)

