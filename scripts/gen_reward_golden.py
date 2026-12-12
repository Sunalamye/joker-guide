#!/usr/bin/env python3
"""產生 rust-engine/golden/reward.json：用 Python RewardCalculator（預設設定）算出的逐步獎勵。

Rust 的 reward.rs 原本只靠 pytest 的對拍檢查（要先編 joker_core）；有了這份 golden，`cargo test` 自己就能抓到
Rust 獎勵的改動（異變測試也是）。`--check` 只比對、不寫檔（CI 用）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python-env" / "src"))

from joker_env.reward import XMULT_JOKER_IDS_06, RewardCalculator, RewardConfig  # noqa: E402

OUT = ROOT / "rust-engine" / "golden" / "reward.json"
# 0.6：shop_fix 設定的 golden（商店動作、滿槽、錢多、買到 xMult / 非 xMult Joker 的情境多一點）
OUT_SHOP_FIX = ROOT / "rust-engine" / "golden" / "reward_shop_fix.json"
_XM = sorted(XMULT_JOKER_IDS_06)
# 0.6：位勢塑形（configs/reward/pbrs.json）的 golden
OUT_PBRS = ROOT / "rust-engine" / "golden" / "reward_pbrs.json"
PBRS = ROOT / "configs" / "reward" / "pbrs.json"

INT_RANGES = {
    "episode_step": (0, 2000), "chips": (0, 10**6), "blind_target": (-5, 10**6), "ante": (0, 10),
    "stage": (0, 4), "blind_type": (-1, 3), "plays_left": (-1, 8), "discards_left": (-1, 6),
    "money": (-30, 200), "score_delta": (-5, 10**6), "money_delta": (-30, 30), "last_action_type": (-1, 16),
    "last_action_cost": (0, 20), "joker_count": (0, 6), "joker_slot_limit": (1, 6), "game_end": (0, 2),
    "cards_played": (0, 5), "cards_discarded": (0, 5), "hand_type": (-1, 12), "tag_id": (-1, 23),
    "consumable_id": (-1, 51), "joker_sold_id": (-1, 149), "best_shop_joker_cost": (0, 12),
    "boss_blind_id": (-1, 27), "reroll_count_this_shop": (0, 8), "shop_item_bought": (-1, 4),
}
FLOAT_RANGES = {
    "flush_potential": 1.0, "straight_potential": 1.0, "pairs_potential": 1.0, "joker_chip_contrib": 1.0,
    "joker_mult_contrib": 1.0, "joker_xmult_contrib": 1.0, "score_efficiency": 50.0, "shop_quality_score": 1.0,
}


def random_info(rng: np.random.Generator, prev: dict | None, shop_fix: bool = False) -> dict:
    d = {k: int(rng.integers(lo, hi + 1)) for k, (lo, hi) in INT_RANGES.items()}
    if shop_fix:
        d["joker_bought_id"] = int(rng.choice([-1, int(rng.integers(0, 160)), int(rng.choice(_XM))]))
    # 讓相鄰步驟常常相關（同 Ante、錢與 Joker 數接近），才會走到「與上一步比較」的分支
    if prev is not None and rng.random() < 0.7:
        for k in ("ante", "joker_count", "joker_slot_limit", "stage", "blind_type"):
            d[k] = prev[k]
        d["money"] = prev["money"] + d["money_delta"]
    # 邊界值：常見的動作類型、錢與數量不變 / 剛好跨過門檻，好讓每個分支（含 == 0 的比較）都走得到
    if rng.random() < 0.5:
        d["last_action_type"] = int(rng.choice([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]))
    if rng.random() < 0.3:
        d["money_delta"] = int(rng.choice([-1, 0, 1]))
    if prev is not None and rng.random() < 0.3:
        d["joker_count"] = prev["joker_count"] + int(rng.choice([-1, 0, 1]))
    if shop_fix:
        if rng.random() < 0.6:
            d["last_action_type"] = int(rng.choice([5, 7, 8]))
        if rng.random() < 0.5:
            d["ante"] = int(rng.integers(3, 9))
        if rng.random() < 0.5 and prev is not None:
            prev["joker_count"] = d["joker_slot_limit"] = max(prev["joker_count"], 1)
        if rng.random() < 0.4:
            d["money"] = int(rng.integers(20, 80))
            if prev is not None:
                prev["money"] = d["money"] - d["money_delta"]
    d["blind_cleared"] = bool(rng.random() < 0.15)
    for k, hi in FLOAT_RANGES.items():
        d[k] = float(np.float32(rng.random() * hi))  # f32 精度，與 EnvInfo 相同
    return d


def render_shop_fix() -> str:
    rng = np.random.default_rng(20261213)
    cfg = RewardConfig(shop_fix=True)
    cases = []
    for _ in range(300):
        calc = RewardCalculator(cfg)
        infos, prev = [], None
        for _ in range(int(rng.integers(2, 12))):
            info = random_info(rng, prev, shop_fix=True)
            infos.append(info)
            prev = info
        # random_info 會改上一步（讓滿槽 / 錢多的情境成立），所以全部產生完再算獎勵
        cases.append([{"info": i, "reward": calc.calculate(dict(i))} for i in infos])
    # 手寫：買到 Joker（xMult / 非 xMult / 沒有 id）在各 Ante 與 Joker 數下
    base = random_info(np.random.default_rng(8), None)
    base.update(stage=3, money=30, money_delta=0, last_action_type=-1, game_end=0, blind_cleared=False, joker_slot_limit=5)
    for ante in (1, 3, 5, 8):
        for jc in (0, 1, 2, 3, 4):
            for jid in (-1, 0, 23, 74, 111, 120, 159):
                calc = RewardCalculator(cfg)
                first = dict(base, ante=ante, joker_count=jc)
                second = dict(first, joker_count=jc + 1, money=25, money_delta=-5, last_action_type=5,
                              shop_item_bought=1, last_action_cost=5, joker_bought_id=jid)
                cases.append([{"info": first, "reward": calc.calculate(dict(first))},
                              {"info": second, "reward": calc.calculate(dict(second))}])
    return json.dumps(cases, separators=(",", ":")) + "\n"


def render_pbrs() -> str:
    rng = np.random.default_rng(20261214)
    cfg = RewardConfig.from_json(PBRS.read_text())
    cases = []
    for _ in range(150):
        calc = RewardCalculator(cfg)
        steps, prev = [], None
        for _ in range(int(rng.integers(1, 26))):
            info = random_info(rng, prev)
            if rng.random() < 0.5:  # Blind 中的分數進度與跳過 Blind 的分支
                info.update(stage=1, game_end=0)
            if rng.random() < 0.1:
                info.update(last_action_type=9)
            steps.append({"info": info, "reward": calc.calculate(dict(info))})
            prev = info
        cases.append(steps)
    return json.dumps(cases, separators=(",", ":")) + "\n"


def render() -> str:
    rng = np.random.default_rng(20261212)
    cases = []
    for _ in range(150):
        calc = RewardCalculator()
        steps, prev = [], None
        for _ in range(int(rng.integers(1, 26))):
            info = random_info(rng, prev)
            steps.append({"info": info, "reward": calc.calculate(dict(info))})
            prev = info
        cases.append(steps)
    # 手寫的情境：買商店格的每個分支（Joker 數增加 / 不變，錢減少 / 不變，買到消耗品，免費的 Joker / 卡包）
    base = random_info(np.random.default_rng(7), None)
    base.update(stage=3, joker_count=2, money=20, money_delta=0, last_action_type=-1, game_end=0, blind_cleared=False)
    # 卡包（動作 12）：付費 / 免費（Coupon Tag）/ 沒買到 / 舊引擎（-1）
    buys = [(5, 3, -5, 1, 5), (5, 3, 0, 1, 5), (5, 3, 0, 1, 0), (5, 2, 0, 0, 0), (5, 2, -3, 2, 3), (5, 2, -1, 3, 1),
            (5, 1, 0, -1, 0), (5, 3, 0, -1, 0), (5, 3, -4, -1, 4), (12, 2, -4, 4, 4), (12, 2, 0, 4, 0), (12, 2, 0, 0, 0),
            (12, 2, -4, -1, 4), (12, 2, 0, -1, 0), (12, 2, 0, -1, 4), (12, 2, -4, -1, 0)]
    for at, jc, md, bought, cost in buys:
        calc = RewardCalculator()
        first = dict(base)
        second = dict(base, joker_count=jc, money=20 + md, money_delta=md, last_action_type=at,
                      shop_item_bought=bought, last_action_cost=cost)
        cases.append([{"info": first, "reward": calc.calculate(dict(first))},
                      {"info": second, "reward": calc.calculate(dict(second))}])
    return json.dumps(cases, separators=(",", ":")) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for out, text in ((OUT, render()), (OUT_SHOP_FIX, render_shop_fix()), (OUT_PBRS, render_pbrs())):
        if a.check:
            if not out.exists() or out.read_text() != text:
                sys.exit(f"{out.relative_to(ROOT)} is out of date: run scripts/gen_reward_golden.py")
            print(f"{out.name} up to date")
            continue
        out.write_text(text)
        print(f"wrote {out.relative_to(ROOT)} ({len(text) // 1024} KiB)")


if __name__ == "__main__":
    main()
