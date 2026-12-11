"""Run the game's own Lua code on test positions, to produce reference ("golden") results for the engine.

Needs:
  * the Lua sources of a purchased copy of Balatro 1.0.1o, pointed to by BALATRO_SRC
    (nothing from the game is stored in this repository: only the numbers this script prints);
  * `pip install lupa` (it bundles LuaJIT 2.1, the same Lua the game runs on).

A case is a dict (see `score`):
  play / held: lists of cards  {"r": 1..13 (Ace = 1), "s": 0..3 (Spades, Diamonds, Hearts, Clubs),
                                "enh": "bonus"|"mult"|"wild"|"glass"|"steel"|"stone"|"gold"|"lucky",
                                "ed": "foil"|"holo"|"polychrome", "seal": "Gold"|"Red"|"Blue"|"Purple",
                                "perma": extra chips, "debuff": bool}
  jokers: [{"key": "j_joker", "ed": ..., "debuff": bool, "ab": {ability field: value}, "extra": {...} or number}]
  levels: {"Pair": 3}, dollars, hands_left, discards_left, blind ("bl_flint"), roll (fixed pseudorandom value)
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENH = {"bonus": "m_bonus", "mult": "m_mult", "wild": "m_wild", "glass": "m_glass", "steel": "m_steel",
       "stone": "m_stone", "gold": "m_gold", "lucky": "m_lucky"}
HANDS = ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
         "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five"]
# engine HandId index → game name (index 9 is the engine's unused Royal Flush slot)
ENGINE_HANDS = HANDS[:9] + ["Straight Flush"] + HANDS[9:]


class Oracle:
    def __init__(self, src=None):
        from lupa.luajit21 import LuaRuntime

        src = src or os.environ.get("BALATRO_SRC")
        if not src or not Path(src, "card.lua").exists():
            sys.exit("set BALATRO_SRC to the folder with the game's Lua files (card.lua, game.lua, ...)")
        self.L = LuaRuntime(unpack_returned_tuples=True)
        self.L.execute(f"SRC = {src!r}")
        self.L.execute((HERE / "harness.lua").read_text())
        self.g = self.L.globals()

    def _lua(self, obj):
        if isinstance(obj, dict):
            t = self.L.table()
            for k, v in obj.items():
                t[k] = self._lua(v)
            return t
        if isinstance(obj, (list, tuple)):
            t = self.L.table()
            for i, v in enumerate(obj, 1):
                t[i] = self._lua(v)
            return t
        return obj

    @staticmethod
    def _card(c):
        out = {"rank": c["r"], "suit": c["s"]}
        if c.get("enh"):
            out["enh"] = ENH[c["enh"]]
        if c.get("ed"):
            out["edition"] = c["ed"]
        if c.get("seal"):
            out["seal"] = c["seal"]
        if c.get("perma"):
            out["perma"] = c["perma"]
        if c.get("debuff"):
            out["debuff"] = True
        return out

    @staticmethod
    def _joker(j):
        out = {"key": j["key"]}
        # engine-neutral state fields → the game's ability fields for this joker
        ab, extra = dict(j.get("ab", {})), j.get("extra")
        k = j["key"]
        if "chips" in j:
            extra = dict(extra or {}); extra["chips"] = j["chips"]
        if "mult" in j:
            ab["mult"] = j["mult"]
        if "x_mult" in j:
            ab["caino_xmult" if k == "j_caino" else "x_mult"] = j["x_mult"]
        if "n" in j:
            if k == "j_selzer":
                extra = j["n"]
            elif k == "j_yorick":
                ab["yorick_discards"] = j["n"]
            elif k == "j_loyalty_card":
                ab["hands_played_at_create"] = j["n"]
            elif k == "j_rocket":
                extra = dict(extra or {}); extra["dollars"] = j["n"]
            elif k == "j_turtle_bean":
                extra = dict(extra or {}); extra["h_size"] = j["n"]
            elif k == "j_todo_list":
                ab["to_do_poker_hand"] = ENGINE_HANDS[j["n"]]
        if j.get("debuff"):
            # a debuffed joker is an expired Perishable (the only lasting joker debuff; a blind does not clear it)
            ab["perishable"] = True
            ab["perish_tally"] = 0
        if ab:
            j = dict(j, ab=ab)
        if extra is not None:
            j = dict(j, extra=extra)
        if j.get("ed"):
            out["edition"] = j["ed"]
        if j.get("debuff"):
            out["debuff"] = True
        if j.get("ab"):
            out["ability"] = j["ab"]
        if "extra" in j:
            out["extra"] = j["extra"]
        return out

    def score(self, case):
        play = [self._card(c) for c in case["play"]]
        held = [self._card(c) for c in case.get("held", [])]
        jokers = [self._joker(j) for j in case.get("jokers", [])]
        opts = {k: case[k] for k in ("levels", "dollars", "hands_left", "discards_left", "blind", "roll", "deck",
                                     "targets", "hands_played", "tarots_used", "skips") if k in case}
        r = self.g.score_play(self._lua(play), self._lua(held), self._lua(jokers), self._lua(opts))
        last = self.g.LAST
        return {
            "hand": r["hand"],
            "chips": float(last["chips"]) if last else 0.0,
            "mult": float(last["mult"]) if last else 0.0,
            "score": float(r["score"]),
            "dollars": int(r["dollars"]) - int(case.get("dollars", 0)),
        }

    def poker(self, cards, jokers=()):
        """top hand, the hands it contains, and which cards score (indices into `cards`)"""
        r = self.g.poker_info(self._lua([self._card(c) for c in cards]),
                              self._lua([self._joker(j) for j in jokers]))
        contains = [h for h in HANDS if r["contains"][h]]
        scoring = sorted(int(v) - 1 for v in r["scoring"].values())
        return {"hand": r["hand"], "contains": contains, "scoring": scoring}
