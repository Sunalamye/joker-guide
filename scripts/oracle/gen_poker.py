"""Write rust-engine/golden/poker.json: random played hands judged by the game's own code (see oracle.py)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Oracle

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
OUT = Path(__file__).resolve().parents[2] / "rust-engine" / "golden" / "poker.json"
rng = random.Random(20261211)
o = Oracle()
JOKERS = ["j_four_fingers", "j_shortcut", "j_smeared"]


def card():
    # dense ranks / suits so pairs, flushes and straights are common
    c = {"r": rng.choice([1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13]) if rng.random() < 0.7 else rng.randint(1, 13),
         "s": rng.choice([0, 0, 1, 2, 3])}
    x = rng.random()
    if x < 0.08:
        c["enh"] = "wild"
    elif x < 0.13:
        c["enh"] = "stone"
    if rng.random() < 0.08:
        c["debuff"] = True
    return c


cases = []
for i in range(N):
    n = rng.choice([1, 2, 3, 4, 4, 5, 5, 5, 5])
    cards = [card() for _ in range(n)]
    jokers = [{"key": k} for k in JOKERS if rng.random() < 0.25]
    r = o.poker(cards, jokers)
    cases.append({"cards": cards, "jokers": [j["key"] for j in jokers], **r})
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"source": "Balatro 1.0.1o, computed by the game's own code (scripts/oracle)",
                           "cases": cases}, separators=(",", ":")))
print(f"wrote {len(cases)} cases to {OUT}")
