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

from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible
from joker_env.obs_schema import ACTION_TYPE_NAMES

ACTION_NAMES = ACTION_TYPE_NAMES  # 動作類型（引擎 0.6 起 18 個，多了 PLAY_BEST）
BLINDS = {0: "small", 1: "big", 2: "boss", -1: "none"}
# Rust BossBlind::to_int 的順序（見 rust-engine/src/game/blinds.rs）
BOSS_NAMES = dict(enumerate([
    "The Hook", "The Wall", "The Wheel", "The Arm", "The Flint", "The Club", "The Window", "The Head",
    "The Goad", "The Psychic", "The Mouth", "The Eye", "The Plant", "The Serpent", "The Ox", "The House",
    "The Mark", "The Fish", "The Manacle", "The Pillar", "The Needle", "The Water", "Violet Vessel",
    "Crimson Heart", "Cerulean Bell", "Amber Acorn", "Verdant Leaf", "The Tooth",
]))


_BLIND_ORDER = {"small": 0, "big": 1, "boss": 2, "none": 3}


def _pos(key):
    ante, blind = key
    return ante, _BLIND_ORDER.get(blind, 4)


def hazard(where, wins: int, final_ante: int = 8) -> dict:
    """每一關的條件陣亡率 h = P(死在這一關 | 活到這一關)：mean ante 會被長尾拉扯，這個直接指出卡在哪一關。
    活到某一關的局數 = 死在這一關或之後的局數 + 贏的局數。有人活到、但沒有人死的關也列出（died = 0），
    直到最後一個有人到達的關（有贏局時一路到 final_ante 的 Boss）。"""
    last = max((_pos(k) for k in where), default=(1, 0))
    if wins:
        last = max(last, (final_ante, _BLIND_ORDER["boss"]))
    keys = [(a, b) for a in range(1, last[0] + 1) for b in ("small", "big", "boss") if (a, _BLIND_ORDER[b]) <= last]
    keys += [k for k in where if k[1] not in ("small", "big", "boss")]  # "none" 等其他位置
    keys = sorted(set(keys), key=_pos)
    out, alive = {}, sum(where.values()) + wins
    for k in keys:
        died = where.get(k, 0)
        if alive == 0:
            break
        out[f"ante {k[0]} {k[1]}"] = {"reached": alive, "died": died, "hazard": round(died / alive, 4)}
        alive -= died
    return out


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
    check_engine_compatible(ck, f"diagnose {a.fast}")  # 別的引擎版本的觀測寬度不同，不能拿來診斷
    args = ck["args"]
    compact = bool(args.get("compact_obs", False))
    m = ActorCritic.from_checkpoint_args(args, compact).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    deck, stake = args.get("deck") or "red", args.get("stake") or "white"
    env = joker_core.BatchEnv(a.n_envs, seed=a.seed, compact=compact, deck=deck, stake=stake)
    F = {k: i for i, k in enumerate(joker_core.INT_FIELDS)}
    obs, mask, ints, _ = env.reset()
    drop = sorted(set(ck["args"].get("disable_action_types") or ()))  # 消融訓練的 checkpoint：照樣拿掉那些動作
    if drop:
        mask[:, drop] = False
    counts = [collections.Counter() for _ in range(a.n_envs)]
    # 每個環境恰好貢獻 quota 局（與 collect_episodes 相同）：「先結束的前 N 局」會偏向短局＝早輸的局
    quota = -(-a.episodes // a.n_envs)
    per_env = [0] * a.n_envs
    ends, wins = [], 0
    # 每局進過的 Boss Blind（依序；Hieroglyph / Petroglyph 會讓 Ante 數字倒退，所以不能用 Ante 當鍵）
    seen_boss = [[] for _ in range(a.n_envs)]
    in_boss = [False] * a.n_envs
    boss_reached, boss_died = collections.Counter(), collections.Counter()
    while sum(per_env) < quota * a.n_envs:
        with torch.no_grad():
            d, _ = m(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (d.mode() if a.deterministic else d.sample()).cpu().numpy()
        at, aid = actions_to_type_id(act)
        for i, t in enumerate(at):
            counts[i][ACTION_NAMES[t]] += 1
        obs, mask, ints, _, done, _ = env.step(at, aid)
        if drop:
            mask[:, drop] = False
        for i in np.flatnonzero(~done):
            row = ints[i]
            now = row[F["blind_type"]] == 2 and row[F["stage"]] == 1 and row[F["boss_blind_id"]] >= 0
            if now and not in_boss[i]:  # 剛進入一個 Boss Blind：記一次遭遇
                seen_boss[i].append(int(row[F["boss_blind_id"]]))
            in_boss[i] = bool(now)
        for i in np.flatnonzero(done):
            row = ints[i]
            # was_in：結束前那一步還在 Boss Blind 裡（打過 Boss 後在商店撞到步數上限時 blind_type 仍是 Boss，但不算死在 Boss）
            encounters, was_in, seen_boss[i], in_boss[i] = seen_boss[i], in_boss[i], [], False
            if per_env[i] >= quota:  # 這個環境的局數已滿：繼續玩但不記錄
                counts[i] = collections.Counter()
                continue
            per_env[i] += 1
            for b in encounters:
                boss_reached[b] += 1
            # 輸在 Boss Blind：一定是最後一次遭遇（進 Boss Blind 的那一步不會同時結束遊戲）
            if row[F["game_end"]] != 1 and was_in and encounters:
                boss_died[encounters[-1]] += 1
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
        "losses_by_ante_blind": {f"ante {k[0]} {k[1]}": v for k, v in sorted(where.items(), key=lambda kv: _pos(kv[0]))},
        "hazard_by_ante_blind": hazard(where, wins),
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
    out["boss_hazard"] = {
        BOSS_NAMES.get(b, str(b)): {"reached": boss_reached[b], "died": boss_died[b],
                                    "hazard": round(boss_died[b] / boss_reached[b], 4)}
        for b in sorted(boss_reached, key=lambda b: -boss_died[b] / max(1, boss_reached[b]))
    }
    late = [e for e in ends if e["ante"] >= 4]
    if late:
        out["late_losses"] = {  # Ante 4 以後的敗局：差多少分、手上有幾張 Joker、錢
            "count": len(late),
            "at_boss": sum(e["blind"] == "boss" for e in late),
            "score_fraction_of_target": float(np.mean([e["chips"] / max(1, e["target"]) for e in late])),
            "jokers": float(np.mean([e["jokers"] for e in late])),
            "money": float(np.mean([e["money"] for e in late])),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
