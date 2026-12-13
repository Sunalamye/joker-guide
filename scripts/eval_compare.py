"""學習效率對拍（紅線 #4）：同一個環境、同一組 seed、同一個獎勵，評估 SB3 checkpoint 與 fast_ppo checkpoint

    PYTHONPATH=python-env/src python scripts/eval_compare.py --sb3 runs/sb3/model_3145728.zip \
        --fast runs/fast/ckpt_3145728.pt --episodes 1000
"""
import argparse
import json

import numpy as np
import torch

from joker_env.env import _split_observation
from joker_env.fast_ppo import ActorCritic, RustBatchEnv, collect_episodes


def wilson(k: int, n: int, z: float = 1.96):
    """二項比例的 Wilson 95% 信賴區間（勝率很低或很高時比常態近似可靠）"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def run(policy_fn, episodes: int, n_envs: int, seed: int, compact: bool = False, deck: str = "red",
        stake: str = "white", disable_types=(), smart_tarot: bool = False):
    env = RustBatchEnv(n_envs, seed=seed, compact=compact, deck=deck, stake=stake,
                       disable_types=disable_types, smart_tarot=smart_tarot)
    obs, mask = env.reset()

    def step_fn(obs, mask):
        obs, mask, _, _, _, finished, _ = env.step(policy_fn(obs, mask))
        return obs, mask, finished

    # 每個環境恰好 episodes/n_envs 局（舊版取「最先結束的 N 局」，偏向短局＝輸局；2026-12-11 前的數字用舊方法）
    res = collect_episodes(step_fn, obs, mask, episodes, n_envs)
    antes = np.array([r["ante"] for r in res])
    wins = int(sum(r["win"] for r in res))
    return {
        "deck": deck,
        "stake": stake,
        "episodes": len(res),
        "mean_return": float(np.mean([r["ret"] for r in res])),
        "mean_ante": float(antes.mean()),
        "ante>=2": float((antes >= 2).mean()),
        "ante>=3": float((antes >= 3).mean()),
        "win_rate": float(np.mean([r["win"] for r in res])),
        "win_rate_ci95": wilson(wins, len(res)),
        "mean_len": float(np.mean([r["len"] for r in res])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb3")
    ap.add_argument("--fast")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--n-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--deck", default=None, help="牌組（預設：fast checkpoint 訓練時的設定，否則 standard）")
    ap.add_argument("--stake", default=None, help="難度（預設：fast checkpoint 訓練時的設定，否則 white）")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.fast, map_location=dev, weights_only=False) if a.fast else None
    # 兩個策略必須在同一個牌組 / 難度上比較：先決定一次，sb3 與 fast 共用
    ck_args = ck["args"] if ck else {}
    deck = a.deck or ck_args.get("deck") or "red"
    stake = a.stake or ck_args.get("stake") or "white"
    torch.manual_seed(a.seed)  # 策略取樣也固定 seed，重跑同一個 checkpoint 得到相同數字
    out = {}
    if a.sb3:
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(a.sb3, device=dev)

        def sb3_policy(obs, mask):
            dicts = [_split_observation(o) for o in obs]
            batch = {k: np.stack([d[k] for d in dicts]) for k in dicts[0]}
            act, _ = model.predict(batch, action_masks=mask, deterministic=a.deterministic)
            return np.asarray(act)

        out["sb3"] = run(sb3_policy, a.episodes, a.n_envs, a.seed, deck=deck, stake=stake)
        torch.manual_seed(a.seed)
    if a.fast:
        compact = bool(ck["args"].get("compact_obs", False))
        m = ActorCritic.from_checkpoint_args(ck["args"], compact).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()

        @torch.no_grad()
        def fast_policy(obs, mask):
            d, _ = m(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            return (d.mode() if a.deterministic else d.sample()).cpu().numpy()

        out["fast"] = run(fast_policy, a.episodes, a.n_envs, a.seed, compact=compact, deck=deck, stake=stake,
                          disable_types=ck["args"].get("disable_action_types") or (),
                          smart_tarot=bool(ck["args"].get("smart_tarot", False)))
    from joker_env.fast_ppo import engine_version

    out["engine_version"] = engine_version()  # 評估時的引擎規則版本
    if a.fast:
        out["checkpoint_engine_version"] = ck.get("engine_version", "unknown (before 0.2.0)")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
