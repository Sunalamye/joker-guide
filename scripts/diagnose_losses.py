"""Where and how does a checkpoint lose? Plays N games and summarises the state at the end of each.

    PYTHONPATH=python-env/src python scripts/diagnose_losses.py --fast runs/x/ckpt_latest.pt --episodes 500

Every environment contributes exactly ceil(episodes / n_envs) games, like eval_compare.py
(taking the first N games to finish would over-weight short, early-lost games).

Prints, for lost games: the ante and blind they ended on, how far the score was from the target,
plays/discards left, jokers held, money; and the action-type mix per game. Uses the deck/stake stored
in the checkpoint and the evaluation seed of docs/EVALUATION.md.
"""

import argparse
import collections
import json

import numpy as np
import torch

from joker_env.fast_ppo import ActorCritic, actions_to_type_id

ACTION_NAMES = ["SELECT", "PLAY", "DISCARD", "SELECT_BLIND", "CASH_OUT", "BUY_JOKER", "NEXT_ROUND", "REROLL",
                "SELL_JOKER", "SKIP_BLIND", "USE_CONSUMABLE", "BUY_VOUCHER", "BUY_PACK"]
BLINDS = {0: "small", 1: "big", 2: "boss", -1: "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    import joker_core

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    ck = torch.load(a.fast, map_location=dev, weights_only=False)
    args = ck["args"]
    compact = bool(args.get("compact_obs", False))
    m = ActorCritic(args["net_arch"], compact=compact).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    deck, stake = args.get("deck") or "standard", args.get("stake") or "white"
    env = joker_core.BatchEnv(a.n_envs, seed=a.seed, compact=compact, deck=deck, stake=stake)
    F = {k: i for i, k in enumerate(joker_core.INT_FIELDS)}
    obs, mask, ints, _ = env.reset()
    counts = [collections.Counter() for _ in range(a.n_envs)]
    # 每個環境恰好貢獻 quota 局（與 collect_episodes 相同）：「先結束的前 N 局」會偏向短局＝早輸的局
    quota = -(-a.episodes // a.n_envs)
    per_env = [0] * a.n_envs
    ends, wins = [], 0
    while sum(per_env) < quota * a.n_envs:
        with torch.no_grad():
            d, _ = m(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (d.mode() if a.deterministic else d.sample()).cpu().numpy()
        at, aid = actions_to_type_id(act)
        for i, t in enumerate(at):
            counts[i][ACTION_NAMES[t]] += 1
        obs, mask, ints, _, done, _ = env.step(at, aid)
        for i in np.flatnonzero(done):
            row = ints[i]
            if per_env[i] >= quota:  # 這個環境的局數已滿：繼續玩但不記錄
                counts[i] = collections.Counter()
                continue
            per_env[i] += 1
            if row[F["game_end"]] == 1:
                wins += 1
            else:
                ends.append({
                    "ante": int(row[F["ante"]]), "blind": BLINDS.get(int(row[F["blind_type"]]), "?"),
                    "stage": int(row[F["stage"]]), "chips": int(row[F["chips"]]),
                    "target": int(row[F["blind_target"]]), "plays_left": int(row[F["plays_left"]]),
                    "discards_left": int(row[F["discards_left"]]), "jokers": int(row[F["joker_count"]]),
                    "money": int(row[F["money"]]), "step": int(row[F["episode_step"]]),
                    "actions": dict(counts[i]),
                })
            counts[i] = collections.Counter()
    n = len(ends) + wins
    where = collections.Counter((e["ante"], e["blind"]) for e in ends)
    out = {
        "checkpoint": a.fast, "deck": deck, "stake": stake, "games": n, "wins": wins,
        "losses_by_ante_blind": {f"ante {k[0]} {k[1]}": v for k, v in sorted(where.items())},
        "ante1_losses": {},
    }
    a1 = [e for e in ends if e["ante"] == 1]
    if a1:
        def mean(k):
            return float(np.mean([e[k] for e in a1]))
        out["ante1_losses"] = {
            "count": len(a1),
            "score_fraction_of_target": float(np.mean([e["chips"] / max(1, e["target"]) for e in a1])),
            "plays_left": mean("plays_left"), "discards_left": mean("discards_left"),
            "jokers": mean("jokers"), "money": mean("money"), "steps": mean("step"),
            "truncated_at_step_limit": int(sum(e["step"] >= 1500 for e in a1)),
            "action_mix": {k: round(v / len(a1), 1) for k, v in
                           sum((collections.Counter(e["actions"]) for e in a1), collections.Counter()).most_common()},
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
