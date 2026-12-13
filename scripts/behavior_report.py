#!/usr/bin/env python3
"""What a trained agent actually does: hand types, jokers, consumables, vouchers, and one won game told ante by ante.

    PYTHONPATH=python-env/src python scripts/behavior_report.py --fast CKPT --episodes 1000 \\
        --out results/<date>_behavior_<name>.json --story docs/<name>_win.md

The checkpoint and the installed engine must have the same ENGINE_VERSION (as for eval_compare.py). The script only
uses what every engine since 0.3 offers (joker_core.OBS_SCHEMA, INT_FIELDS, BatchEnv), so the same file evaluates
older checkpoints when run from a checkout of their engine. Names come from the engine's Rust source next to this
script (identifiers such as `The_Duo` become "The Duo"); the 150 jokers, 52 consumables, 32 vouchers and 24 tags
have not changed since engine 0.3.

Like JG-Eval v1, every env plays exactly ceil(episodes / n_envs) games (the first games to finish are biased toward
early losses) and actions are sampled unless --deterministic.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
try:  # an older engine's python-env on PYTHONPATH wins (to evaluate its checkpoints)
    import joker_env.fast_ppo  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "python-env" / "src"))

from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible  # noqa: E402

GAME = ROOT / "rust-engine" / "src" / "game"
HAND_NAMES = ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind",
              "Straight Flush", "Royal Flush", "Five of a Kind", "Flush House", "Flush Five"]
BLIND_NAMES = {0: "Small", 1: "Big", 2: "Boss"}
# action types are stable since engine 0.3 (17 = PLAY_BEST from 0.6)
A_PLAY, A_DISCARD, A_SELECT_BLIND, A_CASH_OUT, A_BUY, A_REROLL, A_SELL_J, A_SKIP = 1, 2, 3, 4, 5, 7, 8, 9
A_USE, A_VOUCHER, A_PACK, A_PICK, A_SELL_C, A_PLAY_BEST = 10, 11, 12, 13, 16, 17


def _human(ident: str) -> str:
    s = ident.replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(?<=\s)(Of|The|A)(?=\s)", lambda m: m[1].lower(), s)


def _enum_values(path: Path, enum: str) -> list[tuple[str, int]]:
    text = path.read_text()
    body = text[text.index("{", text.index(f"pub enum {enum}")) + 1:]
    body = body[: body.index("\n}")]
    out, n = [], 0
    for line in body.splitlines():
        line = line.split("//")[0].strip()
        m = re.match(r"([A-Z]\w*)\s*(?:=\s*(\d+))?\s*,", line)
        if m:
            n = int(m[2]) if m[2] else n
            out.append((m[1], n))
            n += 1
    return out


def _all_list(path: Path, enum: str) -> list[str]:
    text = path.read_text()
    i = text.index(f"pub fn all() -> &'static [{enum}]")
    body = text[i: text.index("]", text.index("&[", i) + 2)]
    return re.findall(rf"{enum}::(\w+)", body)


def name_tables() -> dict[str, list[str]]:
    jok = sorted(_enum_values(GAME / "joker.rs", "JokerId"), key=lambda x: x[1])
    cons = (_all_list(GAME / "consumables.rs", "TarotId") + _all_list(GAME / "consumables.rs", "PlanetId")
            + _all_list(GAME / "consumables.rs", "SpectralId"))
    vouchers = re.findall(r"VoucherDef \{ id: VoucherId::\w+, name: \"([^\"]+)\"", (GAME / "vouchers.rs").read_text())
    tags = _all_list(GAME / "tags.rs", "TagId")
    t = {"joker": [_human(n) for n, _ in jok], "consumable": [_human(n) for n in cons],
         "voucher": vouchers, "tag": [_human(n) for n in tags]}
    assert (len(t["joker"]), len(t["consumable"]), len(t["voucher"]), len(t["tag"])) == (150, 52, 32, 24), \
        {k: len(v) for k, v in t.items()}
    return t


# Rust BossBlind::to_int order (same list as scripts/diagnose_losses.py)
BOSS_NAMES = ["The Hook", "The Wall", "The Wheel", "The Arm", "The Flint", "The Club", "The Window", "The Head",
              "The Goad", "The Psychic", "The Mouth", "The Eye", "The Plant", "The Serpent", "The Ox", "The House",
              "The Mark", "The Fish", "The Manacle", "The Pillar", "The Needle", "The Water", "Violet Vessel",
              "Crimson Heart", "Cerulean Bell", "Amber Acorn", "Verdant Leaf", "The Tooth"]


class Layout:
    """Where the fields this report needs sit in the observation (compact or full)."""

    def __init__(self, schema, compact: bool):
        self.compact = compact
        self.pos = {}
        o = 0
        for name, kind, width, _vocab in schema:
            w = width if (kind == "dense" or not compact) else 1
            self.pos[name] = (o, kind, width)
            o += w

    def ids(self, row: np.ndarray, prefix: str, n: int) -> list[int]:
        """id per slot; -1 = empty, -2 = a joker turned face down (Amber Acorn: the observation hides its id)."""
        out = []
        for i in range(n):
            o, _kind, width = self.pos[f"{prefix}{i}.id"]
            if self.compact:
                v = int(round(float(row[o])))
                j = v - 1 if v > 0 else -1
            else:
                seg = row[o:o + width]
                j = int(np.argmax(seg)) if seg.max() > 0.5 else -1
            flags = self.pos.get(f"{prefix}{i}.flags")
            if j < 0 and flags is not None and row[flags[0]] > 0.5:  # first joker flag = face down
                j = -2
            out.append(j)
        return out

    def dense(self, row: np.ndarray, name: str) -> np.ndarray:
        o, _kind, width = self.pos[name]
        return row[o:o + width]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--n-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", default=None, help="JSON summary (stdout if omitted)")
    ap.add_argument("--story", default=None, help="Markdown: one won game, ante by ante")
    a = ap.parse_args()
    import joker_core

    names = name_tables()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    ck = torch.load(a.fast, map_location=dev, weights_only=False)
    check_engine_compatible(ck, f"behavior {a.fast}")
    args = ck["args"]
    compact = bool(args.get("compact_obs", False))
    m = ActorCritic.from_checkpoint_args(args, compact).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    deck, stake = args.get("deck") or "red", args.get("stake") or "white"
    drop = sorted(set(args.get("disable_action_types") or ()))
    env = joker_core.BatchEnv(a.n_envs, seed=a.seed, compact=compact, deck=deck, stake=stake)
    lay = Layout(joker_core.OBS_SCHEMA, compact)
    F = {k: i for i, k in enumerate(joker_core.INT_FIELDS)}
    n_j, n_c = joker_core.JOKER_SLOTS, joker_core.CONSUMABLE_SLOTS
    obs, mask, ints, _ = env.reset()
    if drop:
        mask[:, drop] = False

    quota = -(-a.episodes // a.n_envs)
    per_env = [0] * a.n_envs
    # totals over all counted games
    hands, hands_win = collections.Counter(), collections.Counter()
    bought, acquired, sold = collections.Counter(), collections.Counter(), collections.Counter()
    held_at_end_win, held_at_end_loss = collections.Counter(), collections.Counter()
    used_cons, vouchers_bought = collections.Counter(), collections.Counter()
    actions = collections.Counter()
    games = []  # per game: won, ante, rerolls, skips, money at end, jokers bought
    # per env: the current game's record
    def fresh():
        return {"blinds": [], "cur": None, "shop": [], "rerolls": 0, "skips": 0, "bought": [], "used": [],
                "vouchers": [], "plays_in_blind": collections.Counter()}

    rec = [fresh() for _ in range(a.n_envs)]
    held = [lay.ids(obs[i], "joker", n_j) for i in range(a.n_envs)]
    vown = [lay.dense(obs[i], "vouchers").copy() for i in range(a.n_envs)]
    story = None

    while sum(per_env) < quota * a.n_envs:
        with torch.no_grad():
            d, _ = m(torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev))
            act = (d.mode() if a.deterministic else d.sample()).cpu().numpy()
        at, aid = actions_to_type_id(act)
        prev_ints = ints.copy()
        obs, mask, ints, _, done, _ = env.step(at, aid)
        if drop:
            mask[:, drop] = False
        for i in range(a.n_envs):
            if per_env[i] >= quota:
                continue
            t, row, p = int(at[i]), ints[i], prev_ints[i]
            r = rec[i]
            actions[t] += 1
            info_t = int(row[F["last_action_type"]])
            # hand played (PLAY_BEST reports PLAY)
            if info_t == A_PLAY:
                ht = int(row[F["hand_type"]])
                h = HAND_NAMES[ht] if 0 <= ht < len(HAND_NAMES) else f"(hand_type {ht}, cards {int(row[F['cards_played']])})"
                r["plays_in_blind"][h] += 1
            if t == A_REROLL and row[F["money_delta"]] <= 0 and row[F["last_action_cost"]] >= 0:
                r["rerolls"] += 1
            if t == A_SKIP and row[F["tag_id"]] >= 0:
                r["skips"] += 1
                r["blinds"].append({"ante": int(p[F["ante"]]), "skipped": True,
                                    "tag": names["tag"][int(row[F["tag_id"]])]})
            cid = int(row[F["consumable_id"]])
            if cid >= 0 and t in (A_USE, A_PICK):
                nm = names["consumable"][cid]
                used_cons[nm] += 1
                r["used"].append(nm)
            if not done[i]:
                now = lay.ids(obs[i], "joker", n_j)
                if -2 in now:  # some jokers are face down: keep the last known inventory until they show again
                    now = held[i]
                before, after = collections.Counter(held[i]), collections.Counter(now)
                for j in (after - before):
                    if j >= 0:
                        nm = names["joker"][j]
                        acquired[nm] += 1
                        if t == A_BUY:
                            bought[nm] += 1
                            r["bought"].append(nm)
                        r["shop"].append(f"+{nm}" + ("" if t == A_BUY else f" ({'pack' if t == A_PICK else 'tag/other'})"))
                for j in (before - after):
                    if j >= 0 and t == A_SELL_J:
                        sold[names["joker"][j]] += 1
                        r["shop"].append(f"-{names['joker'][j]} (sold)")
                held[i] = now
                v = lay.dense(obs[i], "vouchers")
                for k in np.flatnonzero((v > 0.5) & (vown[i] < 0.5)):
                    vouchers_bought[names["voucher"][k]] += 1
                    r["vouchers"].append(names["voucher"][k])
                    r["shop"].append(f"voucher {names['voucher'][k]}")
                vown[i] = v.copy()
            # blind finished
            # a blind ends when it is cleared, or when the game is lost inside it (a win ends after the last clear)
            if row[F["blind_cleared"]] or (done[i] and int(row[F["game_end"]]) == 2 and int(p[F["stage"]]) == 1):
                bt = int(p[F["blind_type"]]) if p[F["blind_type"]] >= 0 else int(row[F["blind_type"]])
                boss = int(row[F["boss_blind_id"]]) if bt == 2 else -1
                r["blinds"].append({
                    "ante": int(row[F["ante"]]) if not row[F["blind_cleared"]] else int(p[F["ante"]]),
                    "blind": BLIND_NAMES.get(bt, str(bt)),
                    "boss": BOSS_NAMES[boss] if 0 <= boss < len(BOSS_NAMES) else None,
                    "cleared": bool(row[F["blind_cleared"]]),
                    "score": int(row[F["chips"]]), "target": int(row[F["blind_target"]]),
                    "hands": dict(r["plays_in_blind"]), "plays_left": int(row[F["plays_left"]]),
                    "money": int(row[F["money"]]),
                    "jokers": [names["joker"][j] for j in held[i] if j >= 0],
                    "shop_before": r["shop"],
                })
                r["plays_in_blind"] = collections.Counter()
                r["shop"] = []
            if done[i]:
                won = int(row[F["game_end"]]) == 1
                per_env[i] += 1
                final_hands = collections.Counter()
                for b in r["blinds"]:
                    final_hands.update(b.get("hands", {}))
                hands.update(final_hands)
                if won:
                    hands_win.update(final_hands)
                last_jokers = next((b["jokers"] for b in reversed(r["blinds"]) if "jokers" in b), [])
                (held_at_end_win if won else held_at_end_loss).update(last_jokers)
                games.append({"won": won, "ante": int(row[F["ante"]]), "rerolls": r["rerolls"], "skips": r["skips"],
                              "money_end": int(row[F["money"]]), "jokers_bought": len(r["bought"]),
                              "consumables_used": len(r["used"]), "vouchers": len(r["vouchers"])})
                if won and story is None:
                    story = {"env": i, "game_in_env": per_env[i], "blinds": r["blinds"], "vouchers": r["vouchers"],
                             "consumables_used": r["used"]}
                rec[i] = fresh()
                held[i] = [j for j in lay.ids(obs[i], "joker", n_j)]
                vown[i] = lay.dense(obs[i], "vouchers").copy()

    n = len(games)
    wins = [g for g in games if g["won"]]
    total_plays = sum(hands.values())
    top = lambda c, k=10: [[name, cnt] for name, cnt in c.most_common(k)]  # noqa: E731
    from joker_env.obs_schema import ACTION_TYPE_NAMES

    out = {
        "checkpoint": str(a.fast),
        "engine_version": joker_core.ENGINE_VERSION,
        "checkpoint_engine_version": ck.get("engine_version"),
        "deck": deck, "stake": stake, "games": n, "wins": len(wins), "seed": a.seed,
        "sampling": "mode" if a.deterministic else "sample",
        "mean_ante": float(np.mean([g["ante"] for g in games])),
        "hand_types_played": {k: [v, round(v / total_plays, 4)] for k, v in hands.most_common()},
        "hand_types_played_in_wins": {k: v for k, v in hands_win.most_common()},
        "top_jokers_bought": top(bought),
        "top_jokers_acquired_any_way": top(acquired),
        "top_jokers_sold": top(sold),
        "top_jokers_held_at_end_of_wins": top(held_at_end_win),
        "top_jokers_held_at_end_of_losses": top(held_at_end_loss),
        "consumables_used": top(used_cons, 52),
        "vouchers_bought": top(vouchers_bought, 32),
        "action_share": {ACTION_TYPE_NAMES[k] if k < len(ACTION_TYPE_NAMES) else str(k): round(v / sum(actions.values()), 4)
                         for k, v in actions.most_common()},
        "per_game_means": {k: float(np.mean([g[k] for g in games])) for k in
                           ("rerolls", "skips", "money_end", "jokers_bought", "consumables_used", "vouchers")},
        "per_won_game_means": {k: float(np.mean([g[k] for g in wins])) for k in
                               ("rerolls", "skips", "money_end", "jokers_bought", "consumables_used", "vouchers")}
        if wins else {},
        "story_game": story,
    }
    text = json.dumps(out, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    if a.story and story:
        Path(a.story).write_text(render_story(story, out) + "\n")


def render_story(story, out) -> str:
    lines = [f"# One won game, ante by ante ({out['checkpoint_engine_version']} checkpoint, {out['deck']} deck, "
             f"{out['stake']} stake)", "",
             "Generated by `scripts/behavior_report.py`: the first game won during the run, not a picked highlight. "
             "Score is the final score of the blind against its target; hands are the hand types played in that blind.",
             ""]
    ante = None
    for b in story["blinds"]:
        if b["ante"] != ante:
            ante = b["ante"]
            lines += ["", f"## Ante {ante}", ""]
        if b.get("skipped"):
            lines.append(f"- skipped a blind for **{b['tag']}**")
            continue
        if b["shop_before"]:
            lines.append(f"- shop / packs before this blind: {', '.join(b['shop_before'])}")
        hands = ", ".join(f"{k} ×{v}" for k, v in sorted(b["hands"].items(), key=lambda x: -x[1])) or "none"
        boss = f" ({b['boss']})" if b["boss"] else ""
        res = "cleared" if b["cleared"] else "lost"
        lines.append(f"- **{b['blind']}{boss}**: {res}, {b['score']:,} / {b['target']:,} with {hands}; "
                     f"{b['plays_left']} hand{'' if b['plays_left'] == 1 else 's'} left, ${b['money']} after; jokers: {', '.join(b['jokers']) or 'none'}")
    if story["consumables_used"]:
        lines += ["", f"Consumables used: {', '.join(story['consumables_used'])}."]
    if story["vouchers"]:
        lines.append(f"Vouchers bought: {', '.join(story['vouchers'])}.")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
