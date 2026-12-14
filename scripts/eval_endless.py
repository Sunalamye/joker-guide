"""Evaluate a trained fast_ppo checkpoint in Balatro Endless Mode (beyond Ante 8).

Reports Ante distribution (Ante 8/9/10/11/12+), max Ante reached, highest single-hand
score (chips), median/mean best-hand score per run, and top runs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import joker_core
import numpy as np
import torch

from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible, engine_version


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", required=True, help="Path to fast_ppo .pt checkpoint")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deck", default=None)
    ap.add_argument("--stake", default=None)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.fast, map_location=dev, weights_only=False)
    check_engine_compatible(ck, f"eval_endless {a.fast}")
    compact = bool(ck["args"].get("compact_obs", False))
    model = ActorCritic.from_checkpoint_args(ck["args"], compact).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(a.seed)

    deck = a.deck or ck["args"].get("deck") or "red"
    stake = a.stake or ck["args"].get("stake") or "white"
    disable_types = sorted(set(ck["args"].get("disable_action_types") or []))
    smart_tarot = bool(ck["args"].get("smart_tarot", False))
    auto_forced = bool(ck["args"].get("auto_forced", False))

    core = joker_core.BatchEnv(a.n_envs, seed=a.seed, compact=compact, deck=deck, stake=stake,
                               endless=True, smart_tarot=smart_tarot, auto_forced=auto_forced)
    obs, mask, _, _ = core.reset()
    mask = np.asarray(mask, dtype=bool)
    if disable_types:
        mask[:, disable_types] = False

    quota = -(-a.episodes // a.n_envs)
    per_env = [0] * a.n_envs
    cur_best_hand = np.zeros(a.n_envs, dtype=np.int64)
    cur_total_score = np.zeros(a.n_envs, dtype=np.int64)
    cur_max_ante = np.ones(a.n_envs, dtype=np.int64)
    cur_steps = np.zeros(a.n_envs, dtype=np.int64)
    records = []

    while len(records) < quota * a.n_envs:
        with torch.no_grad():
            dist = model.policy(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (dist.mode() if a.deterministic else dist.sample()).cpu().numpy()
        at, aid = actions_to_type_id(act)
        obs, mask, info_i, _info_f, done, _trunc = core.step(at, aid)
        mask = np.asarray(mask, dtype=bool)
        if disable_types:
            mask[:, disable_types] = False
        # info_i columns: 4=ante, 10=score_delta (see rust-engine/py/src/lib.rs write_info)
        antes = np.asarray(info_i[:, 4], dtype=np.int64)
        deltas = np.asarray(info_i[:, 10], dtype=np.int64)
        dones = np.asarray(done, dtype=bool)

        cur_steps += 1
        cur_max_ante = np.maximum(cur_max_ante, antes)
        pos_delta = np.maximum(deltas, 0)
        cur_best_hand = np.maximum(cur_best_hand, pos_delta)
        cur_total_score += pos_delta

        for i in np.flatnonzero(dones):
            if per_env[i] < quota:
                per_env[i] += 1
                records.append({
                    "ante": int(cur_max_ante[i]),
                    "best_hand_score": int(cur_best_hand[i]),
                    "total_score": int(cur_total_score[i]),
                    "steps": int(cur_steps[i]),
                })
            cur_best_hand[i] = 0
            cur_total_score[i] = 0
            cur_max_ante[i] = 1
            cur_steps[i] = 0

    antes_all = [r["ante"] for r in records]
    best_hands = [r["best_hand_score"] for r in records]
    hist = {str(k): int(v) for k, v in sorted(Counter(antes_all).items())}
    n = len(records)
    reach = {f"ante>={k}": float(sum(x >= k for x in antes_all) / n) for k in (8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 39)}
    wins_endless = sum(x >= 39 for x in antes_all)
    top10 = sorted(records, key=lambda r: (r["ante"], r["best_hand_score"]), reverse=True)[:10]

    summary = {
        "checkpoint": a.fast,
        "engine_version": engine_version(),
        "deck": deck,
        "stake": stake,
        "endless": True,
        "episodes": n,
        "seed": a.seed,
        "deterministic": bool(a.deterministic),
        "mean_ante": float(np.mean(antes_all)),
        "median_ante": float(np.median(antes_all)),
        "max_ante": int(max(antes_all)),
        "max_single_hand_score": int(max(best_hands)),
        "p95_single_hand_score": float(np.percentile(best_hands, 95)),
        "median_single_hand_score": float(np.median(best_hands)),
        "mean_single_hand_score": float(np.mean(best_hands)),
        "reach_rates": reach,
        "ante_hist": hist,
        "top10_runs": top10,
    }
    text = json.dumps(summary, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
