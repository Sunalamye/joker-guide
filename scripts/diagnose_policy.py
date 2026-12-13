"""策略診斷：輸在哪裡？每局記錄死亡時的 ante / blind / 剩餘出牌，以及 Ante 1 的動作分佈。

    PYTHONPATH=python-env/src python scripts/diagnose_policy.py runs/x/ckpt_latest.pt [--episodes 500] [--deterministic]
"""
import argparse
import collections
import json

import numpy as np
import torch

import joker_core as jc
from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible
from joker_env.obs_schema import ACTION_TYPE_NAMES

ACTION_NAMES = ACTION_TYPE_NAMES  # 動作類型（引擎 0.6 起 18 個，多了 PLAY_BEST）
BLIND = {0: "small", 1: "big", 2: "boss"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--deck", default=None, help="預設：checkpoint 訓練時的設定，否則 standard")
    ap.add_argument("--stake", default=None, help="預設：checkpoint 訓練時的設定，否則 white")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    check_engine_compatible(ck, f"diagnose {a.ckpt}")  # 別的引擎版本的觀測寬度不同，不能拿來診斷
    compact = bool(ck["args"].get("compact_obs", False))
    m = ActorCritic.from_checkpoint_args(ck["args"], compact).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    F = {k: i for i, k in enumerate(jc.INT_FIELDS)}
    n = a.n_envs
    # 用 checkpoint 訓練時的牌組 / 難度（與 eval_compare 相同的預設），並寫進報告
    deck = a.deck or ck["args"].get("deck") or "red"
    stake = a.stake or ck["args"].get("stake") or "white"
    env = jc.BatchEnv(n, seed=a.seed, compact=compact, deck=deck, stake=stake)
    obs, mask, _, _ = env.reset(None)
    quota = -(-a.episodes // n)
    per_env = [0] * n
    deaths = collections.Counter()
    ante1_actions = collections.Counter()
    all_actions = collections.Counter()
    plays_at_death, discards_at_death, frac_at_death = [], [], []
    antes, wins = [], 0
    while sum(per_env) < quota * n:
        with torch.no_grad():
            d, _ = m(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (d.mode() if a.deterministic else d.sample()).cpu().numpy()
        at, aid = actions_to_type_id(act)
        obs, mask, ii, ff, done, _ = env.step(at.astype(np.int64), aid.astype(np.int64))
        for k in range(n):
            if per_env[k] >= quota:
                continue
            t = int(ii[k, F["last_action_type"]])
            all_actions[ACTION_NAMES[t] if 0 <= t < len(ACTION_NAMES) else t] += 1
            if ii[k, F["ante"]] == 1:
                ante1_actions[ACTION_NAMES[t] if 0 <= t < len(ACTION_NAMES) else t] += 1
            if done[k]:
                per_env[k] += 1
                ante = int(ii[k, F["ante"]])
                antes.append(ante)
                if ii[k, F["game_end"]] == 1:
                    wins += 1
                    continue
                deaths[(ante, BLIND.get(int(ii[k, F["blind_type"]]), "?"))] += 1
                plays_at_death.append(int(ii[k, F["plays_left"]]))
                discards_at_death.append(int(ii[k, F["discards_left"]]))
                tgt = max(1, int(ii[k, F["blind_target"]]))
                frac_at_death.append(int(ii[k, F["chips"]]) / tgt)
    tot = sum(all_actions.values())
    a1 = sum(ante1_actions.values())
    out = {
        "checkpoint": a.ckpt, "steps": ck["num_timesteps"], "deterministic": a.deterministic,
        "deck": deck, "stake": stake,
        "episodes": len(antes), "mean_ante": float(np.mean(antes)), "win_rate": wins / len(antes),
        "deaths_by_ante_blind": {f"ante{k[0]}_{k[1]}": v for k, v in sorted(deaths.items())[:12]},
        "at_death_mean_plays_left": float(np.mean(plays_at_death)) if plays_at_death else None,
        "at_death_mean_discards_left": float(np.mean(discards_at_death)) if discards_at_death else None,
        "at_death_mean_score_fraction": float(np.mean(frac_at_death)) if frac_at_death else None,
        "ante1_action_share": {k: round(v / a1, 3) for k, v in ante1_actions.most_common()},
        "action_share": {k: round(v / tot, 3) for k, v in all_actions.most_common()},
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
