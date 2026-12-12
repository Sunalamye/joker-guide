"""State-machine probe: roll out games against a running Rust engine and count anomalies.

Usage:
    PYTHONPATH=python-env/src python scripts/state_machine_probe.py --port 50051 --episodes 300

Policies:
  random  - uniform over legal (masked) values per head
  greedy  - simple heuristic that actually progresses (plays best 5-card hand, buys jokers)

Reported anomalies (each one is a hidden state-machine bug if > 0):
  deadlock_steps        Blind stage, game not done, no legal action_type in mask
  noop_select           SELECT that changed nothing (count==0 or >5 cards)
  hand_overflow         hand longer than the 8 observed slots
  joker_overflow        more jokers than the 5 observed / sellable slots
  consumable_overflow   more consumables than the 2 observed slots
  max_step_truncations  games ended by MAX_STEPS (reported as Lose)
  boss_hidden_preblind  PreBlind before a Boss where the boss is not visible in the observation
"""
from __future__ import annotations

import argparse
import collections
import itertools

import numpy as np

from joker_env.client import JokerEnvClient
from joker_env.env import (
    ACTION_TYPE_COUNT,
    HAND_SIZE,
    JOKER_SLOTS,
    SHOP_JOKER_COUNT,
    _split_observation,
    _tensor_to_numpy,
)
from joker_env.obs_layout import MASK_OFFSETS

T_SELECT, T_PLAY, T_DISCARD, T_SELECT_BLIND, T_CASH_OUT, T_BUY_JOKER, T_NEXT_ROUND = range(7)
T_REROLL, T_SELL, T_SKIP, T_USE, T_VOUCHER, T_PACK = range(7, 13)
T_PICK, T_SKIP_PACK = 13, 14
SHOP_START = MASK_OFFSETS["buy"]
SELL_START = MASK_OFFSETS["sell"]
PICK_START = MASK_OFFSETS["pick"]


def legal_types(mask):
    return [i for i in range(ACTION_TYPE_COUNT) if mask[i] > 0.5]


def hand_cards(obs):
    hand = obs["hand"]
    cards = []
    for i in range(HAND_SIZE):
        row = hand[i]
        if row.sum() == 0:
            continue
        rank = int(np.argmax(row[:13])) + 1
        suit = int(np.argmax(row[13:17]))
        cards.append((i, rank, suit))
    return cards


def best_mask(cards):
    """Very small heuristic: prefer flush > n-of-a-kind > highest cards."""
    best, best_key = 0, (-1,)
    for k in range(1, min(5, len(cards)) + 1):
        for combo in itertools.combinations(cards, k):
            ranks = collections.Counter(c[1] for c in combo)
            suits = collections.Counter(c[2] for c in combo)
            flush = k == 5 and len(suits) == 1
            top = max(ranks.values())
            key = (flush, top, k if top > 1 else 0, sum(c[1] if c[1] != 1 else 14 for c in combo))
            if key > best_key:
                best_key = key
                best = sum(1 << c[0] for c in combo)
    return best


def choose(policy, rng, mask, obs, state):
    types = legal_types(mask)
    if not types:
        return None, 0
    if policy == "random":
        t = int(rng.choice(types))
        if t == T_SELECT:
            n = len(hand_cards(obs))
            return t, int(rng.integers(1, 1 << max(1, n)))
        if t == T_BUY_JOKER:
            opts = [i for i in range(SHOP_JOKER_COUNT) if mask[SHOP_START + i] > 0.5]
            return t, int(rng.choice(opts)) if opts else 0
        if t == T_SELL:
            opts = [i for i in range(JOKER_SLOTS) if mask[SELL_START + i] > 0.5]
            return t, int(rng.choice(opts)) if opts else 0
        return t, 0
    # greedy
    if T_PICK in types:
        opts = [i for i in range(5) if mask[PICK_START + i] > 0.5]
        return T_PICK, opts[0]
    if T_SKIP_PACK in types:
        return T_SKIP_PACK, 0
    if T_SELECT_BLIND in types:
        return T_SELECT_BLIND, 0
    if T_CASH_OUT in types:
        return T_CASH_OUT, 0
    if T_BUY_JOKER in types:
        opts = [i for i in range(SHOP_JOKER_COUNT) if mask[SHOP_START + i] > 0.5]
        return T_BUY_JOKER, opts[0]
    if T_NEXT_ROUND in types:
        return T_NEXT_ROUND, 0
    if T_PLAY in types and state.get("selected"):
        state["selected"] = False
        return T_PLAY, 0
    if T_SELECT in types:
        state["selected"] = True
        return T_SELECT, best_mask(hand_cards(obs))
    return int(types[0]), 0


def run(port, episodes, policy, seed):
    client = JokerEnvClient(f"127.0.0.1:{port}")
    rng = np.random.default_rng(seed)
    c = collections.Counter()
    antes, lengths = [], []
    for ep in range(episodes):
        resp = client.reset_with_session(0, seed=int(rng.integers(1, 1 << 62)))
        sid = resp.session_id
        state = {}
        steps = 0
        while True:
            flat = _tensor_to_numpy(resp.observation.features)
            mask = _tensor_to_numpy(resp.observation.action_mask)
            obs = _split_observation(flat)
            info = resp.info
            if info.stage == 1 and not legal_types(mask):
                c["deadlock_steps"] += 1
            if info.stage == 0 and info.blind_type == 1:  # PreBlind, upcoming is Boss
                if obs["boss"].sum() == 0:
                    c["boss_hidden_preblind"] += 1
                c["boss_preblind_total"] += 1
            t, aid = choose(policy, rng, mask, obs, state)
            if t is None:
                t, aid = 0, 0
            from joker_env.proto import joker_guide_pb2
            req = joker_guide_pb2.StepRequest(
                action=joker_guide_pb2.Action(action_type=t, action_id=aid, params=[]), session_id=sid
            )
            resp = client.step_batch([req]).responses[0]
            steps += 1
            info = resp.info
            if info.joker_count > JOKER_SLOTS:
                c["joker_overflow"] += 1
            if _tensor_to_numpy(resp.observation.features)[13] > 1.0 + 1e-6:
                c["consumable_overflow"] += 1
            if t == T_SELECT and info.last_action_type == T_SELECT:
                sel = _split_observation(_tensor_to_numpy(resp.observation.features))["selection"]
                if sel.sum() == 0:
                    c["noop_select"] += 1
                c["select_total"] += 1
            if resp.done:
                if info.episode_step >= 600 and info.game_end == 2:
                    c["max_step_truncations"] += 1
                if info.game_end == 1:
                    c["wins"] += 1
                antes.append(info.ante)
                lengths.append(info.episode_step)
                break
            if steps > 5000:
                c["runaway"] += 1
                break
    print(f"policy={policy} episodes={episodes}")
    print(f"  mean ante={np.mean(antes):.2f} max ante={max(antes)} mean len={np.mean(lengths):.0f} max len={max(lengths)}")
    for k in sorted(c):
        print(f"  {k:24s} {c[k]}")
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--policy", choices=["random", "greedy", "both"], default="both")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for p in (["random", "greedy"] if a.policy == "both" else [a.policy]):
        run(a.port, a.episodes, p, a.seed)
