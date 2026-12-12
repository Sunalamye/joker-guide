"""0.3 版的觀測與動作版面（依 obs_schema.py 推出，不再手寫偏移）。

觀測：
- 完整觀測（FULL_SIZE）：SCHEMA 依序排列，id 欄位是 one-hot。
- 緊湊觀測（COMPACT_SIZE）：id 欄位只佔一格（id+1，0 = 沒有）。
- Dict 觀測：把同一組的欄位（hand0.*、hand1.* …）切成 (槽位數, 每格寬度) 的陣列，key 是組名。

動作（MultiDiscrete，順序與 Rust action_mask::mask_offsets 相同）：
action_type、每張手牌選或不選、Blind、買商店格、賣 Joker、Reroll、Skip、用消耗品、買 Voucher、
買卡包、拿卡包裡的牌、賣消耗品。
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from joker_env.obs_schema import (
    ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_BUY_PACK,
    ACTION_TYPE_BUY_VOUCHER,
    ACTION_TYPE_COUNT,
    ACTION_TYPE_PICK_PACK_CARD,
    ACTION_TYPE_SELECT,
    ACTION_TYPE_SELECT_BLIND,
    ACTION_TYPE_SELL_CONSUMABLE,
    ACTION_TYPE_SELL_JOKER,
    ACTION_TYPE_USE_CONSUMABLE,
    COMPACT_SIZE,
    CONSUMABLE_SLOT_COUNT,
    FULL_SIZE,
    HAND_SIZE,
    JOKER_SLOTS,
    PACK_SLOTS,
    SCHEMA,
    SHOP_JOKER_COUNT,
    SHOP_PACK_COUNT,
    SHOP_VOUCHER_COUNT,
)

# ----------------------------------------------------------------------------
# 觀測
# ----------------------------------------------------------------------------
FIELD_OFFSETS: Dict[str, Tuple[int, int]] = {}  # 名稱 → (完整觀測起點, 寬度)
COMPACT_OFFSETS: Dict[str, Tuple[int, int]] = {}  # 名稱 → (緊湊觀測起點, 佔幾格)
_o = _c = 0
for _name, _kind, _w, _v in SCHEMA:
    FIELD_OFFSETS[_name] = (_o, _w)
    _cw = _w if _kind == "dense" else 1
    COMPACT_OFFSETS[_name] = (_c, _cw)
    _o += _w
    _c += _cw
assert _o == FULL_SIZE
assert (_c + 7) // 8 * 8 == COMPACT_SIZE


def _group_of(name: str) -> Tuple[str, Optional[int]]:
    """'hand3.rank' → ('hand', 3)；'shop_voucher1.id' → ('shop_voucher', 1)；'open_pack.kind' → ('open_pack', None)"""
    head = name.split(".")[0]
    m = re.fullmatch(r"([a-z_]+?)(\d+)", head)
    if m:
        return m.group(1), int(m.group(2))
    return head, None


# 組名 → (起點, 槽位數, 每格寬度)；有編號的組是 (槽位, 寬度)，沒有的是一維
_start: Dict[str, int] = {}  # 組 → 第一個欄位的起點（dict 保持 SCHEMA 的順序）
_total: Dict[str, int] = {}
_slots: Dict[str, int] = {}
SLOTTED = set()  # 有編號（hand0、hand1…）的組
for _name, _kind, _w, _v in SCHEMA:
    _g, _slot = _group_of(_name)
    _start.setdefault(_g, FIELD_OFFSETS[_name][0])
    _total[_g] = _total.get(_g, 0) + _w
    if _slot is not None:
        SLOTTED.add(_g)
        _slots[_g] = max(_slots.get(_g, 0), _slot + 1)
GROUPS: "OrderedDict[str, Tuple[int, int, int]]" = OrderedDict()
_end = 0
for _g, _gs in _start.items():
    _n = _slots.get(_g, 1)
    if _gs != _end or _total[_g] % _n:
        raise AssertionError(f"group {_g} is not contiguous / evenly slotted")
    GROUPS[_g] = (_gs, _n, _total[_g] // _n)
    _end = _gs + _total[_g]
if _end != FULL_SIZE:
    raise AssertionError("groups do not cover the observation")


def group_shape(g: str) -> Tuple[int, ...]:
    _, n, per = GROUPS[g]
    return (n, per) if g in SLOTTED else (per,)


def split_observation(flat: np.ndarray) -> Dict[str, np.ndarray]:
    """完整觀測 → Dict（每組一個陣列）"""
    flat = np.asarray(flat, dtype=np.float32).ravel()
    out: Dict[str, np.ndarray] = {}
    for g, (s, n, per) in GROUPS.items():
        out[g] = flat[s : s + n * per].reshape(group_shape(g))
    return out


def join_observation(groups: Dict[str, "np.ndarray"]):
    """split_observation 的反向（numpy 或 torch，最前面一維可以是 batch）"""
    parts = []
    for g in GROUPS:
        v = groups[g]
        lead = v.shape[: v.ndim - len(group_shape(g))]
        parts.append(v.reshape(*lead, -1))
    if hasattr(parts[0], "detach"):
        import torch

        return torch.cat(parts, dim=-1)
    return np.concatenate(parts, -1)


# ----------------------------------------------------------------------------
# 動作
# ----------------------------------------------------------------------------
ACTION_PARAM_SIZES: List[int] = [
    ACTION_TYPE_COUNT,  # action_type
    *([2] * HAND_SIZE),  # 每張手牌選或不選
    3,  # Blind
    SHOP_JOKER_COUNT,  # 買商店格（Joker / 消耗品 / 撲克牌）
    JOKER_SLOTS,  # 賣 Joker
    1,  # Reroll
    1,  # Skip Blind
    CONSUMABLE_SLOT_COUNT,  # 用消耗品
    SHOP_VOUCHER_COUNT,  # 買 Voucher
    SHOP_PACK_COUNT,  # 買卡包
    PACK_SLOTS,  # 拿卡包裡的牌
    CONSUMABLE_SLOT_COUNT,  # 賣消耗品
]
ACTION_MASK_SIZE = sum(ACTION_PARAM_SIZES)

_COL_BLIND = 1 + HAND_SIZE
# action_type → 參數所在的 MultiDiscrete 欄（SELECT 讀手牌欄，其餘沒有參數）
PARAM_COLUMN: Dict[int, int] = {
    ACTION_TYPE_SELECT_BLIND: _COL_BLIND,
    ACTION_TYPE_BUY_JOKER: _COL_BLIND + 1,
    ACTION_TYPE_SELL_JOKER: _COL_BLIND + 2,
    ACTION_TYPE_USE_CONSUMABLE: _COL_BLIND + 5,
    ACTION_TYPE_BUY_VOUCHER: _COL_BLIND + 6,
    ACTION_TYPE_BUY_PACK: _COL_BLIND + 7,
    ACTION_TYPE_PICK_PACK_CARD: _COL_BLIND + 8,
    ACTION_TYPE_SELL_CONSUMABLE: _COL_BLIND + 9,
}
assert len(ACTION_PARAM_SIZES) == _COL_BLIND + 10

# 遮罩裡每一段的起點（與 Rust mask_offsets 相同）
MASK_OFFSETS: Dict[str, int] = {}
_names = ["types", "select", "blind", "buy", "sell", "reroll", "skip", "use", "voucher", "pack", "pick", "sell_c"]
_sizes = [ACTION_TYPE_COUNT, HAND_SIZE * 2, *ACTION_PARAM_SIZES[_COL_BLIND:]]
_o = 0
for _n, _s in zip(_names, _sizes):
    MASK_OFFSETS[_n] = _o
    _o += _s
assert _o == ACTION_MASK_SIZE


def parse_action(action) -> Tuple[int, int]:
    """MultiDiscrete 動作 → (action_type, action_id)"""
    if isinstance(action, (int, np.integer)):
        return int(action), 0
    action = np.asarray(action, dtype=int).ravel()
    if action.size < 1:
        return 0, 0
    at = int(action[0])
    if at < 0 or at >= ACTION_TYPE_COUNT:
        at = 0
    if at == ACTION_TYPE_SELECT:
        mask = 0
        for i, flag in enumerate(action[1 : 1 + HAND_SIZE]):
            if flag:
                mask |= 1 << i
        return at, mask
    col = PARAM_COLUMN.get(at)
    if col is None or action.size <= col:
        return at, 0
    return at, int(action[col])
