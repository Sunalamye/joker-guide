"""Discard cases judged by the game's own code (see oracle.py).

    python scripts/oracle/gen_discard.py --golden          # rust-engine/golden/discard.json
    python scripts/oracle/gen_discard.py --fuzz N out SEED  # local differential testing
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Oracle, HANDS  # noqa: E402
from gen_scoring import card  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JOKERS = ["j_ramen", "j_yorick", "j_trading", "j_castle", "j_mail", "j_hit_the_road", "j_green_joker",
          "j_faceless", "j_burnt", "j_blueprint", "j_brainstorm", "j_smeared", "j_pareidolia", "j_joker"]
STATE = {"j_ramen": ("x_mult", 1.0, 2.0), "j_yorick": ("n", 1, 23), "j_castle": ("chips", 0, 30),
         "j_hit_the_road": ("x_mult", 1.0, 3.0), "j_green_joker": ("mult", 0, 6)}


def joker(rng, k):
    j = {"key": k}
    if k in STATE:
        f, lo, hi = STATE[k]
        j[f] = rng.randint(lo, hi) if f in ("n", "chips", "mult") else round(rng.uniform(lo, hi) * 100) / 100
    if rng.random() < 0.05:
        j["debuff"] = True
    return j


def case(rng):
    d = [card(rng) for _ in range(rng.choice([1, 1, 2, 3, 4, 5]))]
    for c in d:
        if rng.random() < 0.1:
            c["debuff"] = True
    return {
        "discard": d,
        "held": [card(rng) for _ in range(rng.randint(0, 4))],
        "jokers": [joker(rng, k) for k in rng.sample(JOKERS, rng.randint(1, 5))],
        "dollars": rng.choice([0, 5, 20]),
        "discards_used": rng.choice([0, 0, 1]),
        "hook": rng.random() < 0.15,
        "targets": {"castle_suit": rng.randint(0, 3), "mail_rank": rng.randint(1, 13)},
    }


def run(cases):
    o = Oracle()
    for c in cases:
        opts = {k: c[k] for k in ("dollars", "discards_used", "targets", "hook")}
        r = o.g.discard_play(o._lua([o._card(x) for x in c["discard"]]), o._lua([o._card(x) for x in c["held"]]),
                             o._lua([o._joker(j) for j in c["jokers"]]), o._lua(opts))
        js = []
        for v in r["jokers"].values():
            js.append({"mult": float(v["mult"] or 0), "x_mult": float(v["x_mult"] or 1),
                       "chips": float(v["chips"]) if v["chips"] is not None else None,
                       "n": int(v["yorick"]) if v["yorick"] is not None else None})
        c["expect"] = {"dollars": int(r["dollars"]) - c["dollars"], "jokers": js,
                       "levels": {h: int(r["levels"][h]) for h in HANDS}, "tarots": int(r["tarots"]),
                       "removed": int(r["removed"])}
    return cases


if __name__ == "__main__":
    if "--golden" in sys.argv:
        rng = random.Random(20261212)
        cases = run([case(rng) for _ in range(300)])
        out = ROOT / "rust-engine" / "golden" / "discard.json"
        out.write_text(json.dumps({"source": "Balatro 1.0.1o, the game's own discard code (scripts/oracle)",
                                   "cases": cases}, separators=(",", ":")))
        print(f"wrote {len(cases)} cases to {out}")
    elif "--fuzz" in sys.argv:
        i = sys.argv.index("--fuzz")
        n, path, seed = int(sys.argv[i + 1]), sys.argv[i + 2], int(sys.argv[i + 3])
        rng = random.Random(seed)
        Path(path).write_text(json.dumps({"cases": run([case(rng) for _ in range(n)])}))
        print(f"wrote {n} cases to {path}")
