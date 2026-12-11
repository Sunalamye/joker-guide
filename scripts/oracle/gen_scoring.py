"""Scoring cases judged by the game's own code (see oracle.py).

    python scripts/oracle/gen_scoring.py --golden          # write rust-engine/golden/scoring.json (fixed seed)
    python scripts/oracle/gen_scoring.py --fuzz 20000 out  # many random cases for local differential testing
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Oracle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# jokers whose effect shows up while scoring a hand (state fields: chips / mult / x_mult / n)
SCORING = {
    "j_joker": {}, "j_greedy_joker": {}, "j_lusty_joker": {}, "j_wrathful_joker": {}, "j_gluttenous_joker": {},
    "j_jolly": {}, "j_zany": {}, "j_mad": {}, "j_crazy": {}, "j_droll": {}, "j_sly": {}, "j_wily": {},
    "j_clever": {}, "j_devious": {}, "j_crafty": {}, "j_half": {}, "j_stencil": {}, "j_four_fingers": {},
    "j_mime": {}, "j_ceremonial": {"mult": (0, 30)}, "j_banner": {}, "j_mystic_summit": {},
    "j_loyalty_card": {"n": (0, 12)}, "j_8_ball": {}, "j_misprint": {}, "j_dusk": {}, "j_raised_fist": {},
    "j_fibonacci": {}, "j_steel_joker": {}, "j_scary_face": {}, "j_abstract": {}, "j_hack": {},
    "j_pareidolia": {}, "j_gros_michel": {}, "j_even_steven": {}, "j_odd_todd": {}, "j_scholar": {},
    "j_business": {}, "j_supernova": {}, "j_ride_the_bus": {"mult": (0, 10)}, "j_space": {},
    "j_blackboard": {}, "j_runner": {"chips": (0, 60)}, "j_ice_cream": {"chips": (5, 100)}, "j_dna": {},
    "j_splash": {}, "j_blue_joker": {}, "j_sixth_sense": {}, "j_constellation": {"x_mult": (1, 3)},
    "j_hiker": {}, "j_green_joker": {"mult": (0, 10)}, "j_superposition": {}, "j_todo_list": {"n": (0, 8)},
    "j_cavendish": {}, "j_card_sharp": {}, "j_red_card": {"mult": (0, 15)}, "j_madness": {"x_mult": (1, 3)},
    "j_square": {"chips": (0, 40)}, "j_seance": {}, "j_vampire": {"x_mult": (1, 2)}, "j_shortcut": {},
    "j_hologram": {"x_mult": (1, 3)}, "j_vagabond": {}, "j_baron": {}, "j_obelisk": {"x_mult": (1, 2)},
    "j_midas_mask": {}, "j_photograph": {}, "j_erosion": {}, "j_reserved_parking": {}, "j_fortune_teller": {},
    "j_stone": {}, "j_lucky_cat": {"x_mult": (1, 3)}, "j_baseball": {}, "j_bull": {}, "j_flash": {"mult": (0, 12)},
    "j_popcorn": {"mult": (4, 20)}, "j_trousers": {"mult": (0, 12)}, "j_ancient": {}, "j_ramen": {"x_mult": (1, 2)},
    "j_walkie_talkie": {}, "j_selzer": {"n": (1, 10)}, "j_castle": {"chips": (0, 30)}, "j_smiley": {},
    "j_campfire": {"x_mult": (1, 3)}, "j_ticket": {}, "j_acrobat": {}, "j_sock_and_buskin": {},
    "j_swashbuckler": {}, "j_smeared": {}, "j_throwback": {}, "j_hanging_chad": {}, "j_rough_gem": {},
    "j_bloodstone": {}, "j_arrowhead": {}, "j_onyx_agate": {}, "j_glass": {"x_mult": (1, 3)},
    "j_flower_pot": {}, "j_blueprint": {}, "j_wee": {"chips": (0, 40)}, "j_idol": {}, "j_seeing_double": {},
    "j_matador": {}, "j_hit_the_road": {"x_mult": (1, 3)}, "j_duo": {}, "j_trio": {}, "j_family": {},
    "j_order": {}, "j_tribe": {}, "j_stuntman": {}, "j_brainstorm": {}, "j_shoot_the_moon": {},
    "j_drivers_license": {}, "j_bootstraps": {}, "j_caino": {"x_mult": (1, 4)}, "j_triboulet": {},
    "j_yorick": {"x_mult": (1, 3)},
}
ENH = [None] * 10 + ["bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky"]
EDS = [None] * 14 + ["foil", "holo", "polychrome"]
SEALS = [None] * 14 + ["Gold", "Red", "Blue", "Purple"]
BOSSES = ["bl_flint", "bl_plant", "bl_head", "bl_goad", "bl_window", "bl_club", "bl_psychic", "bl_final_leaf"]


def card(rng, dense=True):
    c = {"r": rng.choice([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]) if dense else rng.randint(1, 13),
         "s": rng.choice([0, 0, 1, 2, 2, 3])}
    for k, pool in (("enh", ENH), ("ed", EDS), ("seal", SEALS)):
        v = rng.choice(pool)
        if v:
            c[k] = v
    if rng.random() < 0.15:
        c["perma"] = rng.choice([5, 10, 15])
    return c


def shaped_play(rng):
    """random play, biased to real poker hands"""
    kind = rng.random()
    if kind < 0.25:
        r = rng.randint(1, 13)
        cards = [{"r": r, "s": s} for s in rng.sample(range(4), rng.choice([2, 3, 4]))]
    elif kind < 0.4:
        s = rng.randint(0, 3)
        cards = [{"r": r, "s": s} for r in rng.sample(range(1, 14), 5)]
    elif kind < 0.55:
        lo = rng.randint(1, 9)
        cards = [{"r": (lo + i - 1) % 13 + 1, "s": rng.randint(0, 3)} for i in range(5)]
    elif kind < 0.65:
        a, b = rng.sample(range(1, 14), 2)
        cards = [{"r": a, "s": 0}, {"r": a, "s": 1}, {"r": a, "s": 2}, {"r": b, "s": 0}, {"r": b, "s": 3}]
    else:
        cards = [card(rng) for _ in range(rng.randint(1, 5))]
    for c in cards:
        for k, pool in (("enh", ENH), ("ed", EDS), ("seal", SEALS)):
            if k not in c and rng.random() < 0.5:
                v = rng.choice(pool)
                if v:
                    c[k] = v
    rng.shuffle(cards)
    return cards


def joker(rng, key):
    j = {"key": key}
    for field, (lo, hi) in SCORING[key].items():
        j[field] = rng.randint(lo, hi) if field in ("chips", "mult", "n") else round(rng.uniform(lo, hi) * 4) / 4
    if rng.random() < 0.15:
        j["ed"] = rng.choice(["foil", "holo", "polychrome"])
    if rng.random() < 0.04:
        j["debuff"] = True
    return j


def case(rng, n_jokers, boss=None):
    c = {
        "play": shaped_play(rng),
        "held": [card(rng) for _ in range(rng.randint(0, 6))],
        "jokers": [joker(rng, k) for k in rng.sample(sorted(SCORING), n_jokers)],
        "dollars": rng.choice([0, 3, 7, 12, 25, 40]),
        "hands_left": rng.choice([0, 1, 2, 3]),
        "discards_left": rng.choice([0, 1, 3]),
        "roll": rng.choice([0.0, 0.99, 0.3]),
        "targets": {"ancient_suit": rng.randint(0, 3), "idol_rank": rng.randint(1, 13), "idol_suit": rng.randint(0, 3),
                    "castle_suit": rng.randint(0, 3), "mail_rank": rng.randint(1, 13)},
        "tarots_used": rng.choice([0, 0, 2, 5]),
        "skips": rng.choice([0, 0, 1, 3]),
    }
    if rng.random() < 0.3:
        hands = ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House", "Four of a Kind"]
        c["levels"] = {h: rng.randint(1, 5) for h in rng.sample(hands, 3)}
    if boss:
        c["blind"] = boss
    if rng.random() < 0.05:
        c["deck"] = "b_plasma"
    return c


def build(n, seed):
    rng = random.Random(seed)
    out = []
    keys = sorted(SCORING)
    # every scoring joker alone, a few times
    for k in keys:
        for _ in range(2):
            c = case(rng, 0)
            c["jokers"] = [joker(rng, k)]
            out.append(c)
    # single-card plays (DNA, Sixth Sense, Hanging Chad, Half Joker)
    for k in ("j_dna", "j_sixth_sense", "j_hanging_chad", "j_half", "j_photograph"):
        for _ in range(3):
            c = case(rng, rng.randint(0, 2))
            c["play"] = [card(rng)]
            c["jokers"].append(joker(rng, k))
            out.append(c)
    while len(out) < n:
        x = rng.random()
        if x < 0.15:
            out.append(case(rng, 0))
        elif x < 0.25:
            out.append(case(rng, rng.randint(0, 3), boss=rng.choice(BOSSES)))
        else:
            out.append(case(rng, rng.randint(1, 5)))
    # chance effects with Oops! All 6s (M): rolls between the plain and the doubled odds
    chance = ["j_8_ball", "j_business", "j_space", "j_bloodstone", None]
    for k in range(40):
        c = case(rng, rng.randint(0, 1))
        c["play"] = shaped_play(rng)
        for card_ in c["play"]:
            if rng.random() < 0.5:
                card_["enh"] = rng.choice(["lucky", "glass"])
        extra = chance[k % len(chance)]
        if extra:
            c["jokers"].append(joker(rng, extra))
        c["jokers"].append({"key": "j_oops"})
        if k % 4 == 0:
            c["jokers"].append({"key": "j_oops"})
        rng.shuffle(c["jokers"])
        c["roll"] = rng.choice([0.05, 0.15, 0.3, 0.45, 0.6, 0.9])
        out.append(c)
    # DNA announces its copy to the other jokers at once (Hologram grows before it scores)
    for _ in range(4):
        c = case(rng, rng.randint(0, 2))
        c["play"] = [card(rng)]
        c["jokers"] += [joker(rng, "j_dna"), joker(rng, "j_hologram")]
        rng.shuffle(c["jokers"])
        out.append(c)
    return out


def run(cases):
    o = Oracle()
    for c in cases:
        c["expect"] = o.score(c)
    return cases


if __name__ == "__main__":
    if "--golden" in sys.argv:
        cases = run(build(600, 20261211))
        out = ROOT / "rust-engine" / "golden" / "scoring.json"
        out.write_text(json.dumps({"source": "Balatro 1.0.1o, scored by the game's own code (scripts/oracle)",
                                   "cases": cases}, separators=(",", ":")))
        print(f"wrote {len(cases)} cases to {out}")
    elif "--fuzz" in sys.argv:
        i = sys.argv.index("--fuzz")
        n, path = int(sys.argv[i + 1]), sys.argv[i + 2]
        seed = int(sys.argv[i + 3]) if len(sys.argv) > i + 3 else 1
        cases = run(build(n, seed))
        Path(path).write_text(json.dumps({"cases": cases}))
        print(f"wrote {len(cases)} cases to {path}")
