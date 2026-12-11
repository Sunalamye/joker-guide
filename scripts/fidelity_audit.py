"""Compare the engine's content enums with the reference data in data/*.json.

Reports, per category, the count on each side, entries that exist only in the engine and
entries that exist only in the reference data (after name normalisation). It reads the Rust
sources directly, so it needs no build:

    python scripts/fidelity_audit.py            # human-readable report
    python scripts/fidelity_audit.py --json     # machine-readable
    python scripts/fidelity_audit.py --shop     # also list which jokers the shop can offer
                                                # (builds and runs rust-engine/examples/shop_pool_audit.rs)
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "rust-engine" / "src" / "game"
DATA = ROOT / "data"


# engine short names -> official names: the SAME card, only spelled differently.
# (Name-level only: whether the engine implements the effect correctly is a separate question,
# see docs/FIDELITY_AUDIT.md.)
ALIASES = {
    "jokers": {
        "EightBall": "8 Ball", "Ceremonial": "Ceremonial Dagger", "Delayed": "Delayed Gratification",
        "DuskJoker": "Dusk", "Faceless": "Faceless Joker", "Flash": "Flash Card", "Stencil": "Joker Stencil",
        "Merry": "Merry Andy", "Onyx": "Onyx Agate", "Selzer": "Seltzer", "Sixth": "Sixth Sense",
        "Smeared": "Smeared Joker", "Smiley": "Smiley Face", "Stone": "Stone Joker", "Walkie": "Walkie Talkie",
        "Wee": "Wee Joker", "CloudNine": "Cloud 9", "Ticket": "Golden Ticket",
        "Square": "Square Joker", "Ring_Master": "Showman", "OddTodd": "Odd Todd",
    },
    "boss_blinds": {
        "Amber": "Amber Acorn", "Cerulean": "Cerulean Bell", "Crimson": "Crimson Heart", "Verdant": "Verdant Leaf",
        "TheDiamond": "The Window", "TheSpade": "The Goad", "TheHeart": "The Head",
    },
    "vouchers": {"GrabberPlus": "Nacho Tong", "WastefulPlus": "Recyclomancy"},
    "decks": {},
    "tags": {},
}

# placeholder ids: no effect, never offered (the engine marks them "Reserved")
RESERVED = {"jokers": {"BluePrint", "Perkeo_2", "Stuntman_2", "Rough_Gem_2", "Cloud9"}}

# ids whose name resembles a real card but whose effect is a different, invented one;
# they are counted as non-official cards, not as aliases
INVENTED_LOOKALIKES = {
    "jokers": {
        "Even_Steven": "X2 Mult if all cards are even (real Even Steven: even cards give +4 Mult)",
        "Odd_Todd_2": "X2 Mult if all cards are odd (real Odd Todd: odd cards give +31 Chips)",
        "Caino": "X0.1 per face card destroyed (real Canio: X1)",
        "SquareJoker": "+4 Mult per card when the deck has exactly 52 cards (real Square Joker: +4 Chips per 4-card hand)",
        "Trousers": "+4 Mult on Two Pair (real Spare Trousers: gains +2 Mult)",
        "Golden_Ticket": "Gold cards give +$3 at round end (that is the Gold enhancement, not Golden Ticket)",
    },
    "boss_blinds": {
        "TheHead": "hearts only playable in the first hand (the real The Head debuffs hearts: engine TheHeart)",
    },
}


def canonical(cat: str, engine_id: str) -> str:
    if engine_id in RESERVED.get(cat, set()):
        return "reserved:" + engine_id
    if engine_id in INVENTED_LOOKALIKES.get(cat, {}):
        return "invented:" + engine_id
    return norm(ALIASES.get(cat, {}).get(engine_id, engine_id))


def norm(name: str) -> str:
    """lower-case alphanumerics; drops a leading 'the' and trailing 'deck' / 'tag'"""
    s = re.sub(r"[^a-z0-9]", "", name.lower())
    s = re.sub(r"^the", "", s)
    for suffix in ("deck", "tag"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)]
    return s


def enum_variants(path: Path, enum: str) -> list:
    src = path.read_text(encoding="utf-8")
    m = re.search(r"pub enum " + enum + r"\s*\{(.*?)\n\}", src, re.S)
    if not m:
        raise SystemExit(f"enum {enum} not found in {path}")
    body = re.sub(r"//[^\n]*", "", m.group(1))
    body = re.sub(r"#\[[^\]]*\]", "", body)
    return [v.split("=")[0].split("(")[0].split("{")[0].strip() for v in body.split(",") if v.strip()]


def joker_table() -> list:
    src = (GAME / "joker.rs").read_text(encoding="utf-8")
    m = re.search(r"const TABLE: \[JokerId; JOKER_COUNT\] = \[(.*?)\];", src, re.S)
    return re.findall(r"JokerId::(\w+)", m.group(1))


def names(items, key="name_en"):
    return [i[key] if isinstance(i, dict) else i for i in items]


def reference():
    blinds = json.loads((DATA / "blinds.json").read_text(encoding="utf-8"))
    showdown = []
    for b in blinds["showdown_bosses"]:
        showdown.append(b.get("name_en") or b.get("name") or b.get("id"))
    vouchers = json.loads((DATA / "vouchers.json").read_text(encoding="utf-8"))
    v_names = []
    for v in vouchers["vouchers"]:
        v_names.append(v["name_en"])
        if v.get("upgrade"):
            v_names.append(v["upgrade"].get("name_en") or v["upgrade"]["id"])
    return {
        "decks": names(json.loads((DATA / "decks.json").read_text(encoding="utf-8"))["decks"]),
        "tags": names(json.loads((DATA / "tags.json").read_text(encoding="utf-8"))["tags"]),
        "vouchers": v_names,
        "boss_blinds": names(blinds["boss_blinds"]) + showdown,
        "jokers": json.loads((DATA / "joker-ids.json").read_text(encoding="utf-8")),
    }


def engine():
    return {
        "decks": enum_variants(GAME / "decks.rs", "DeckType"),
        "tags": enum_variants(GAME / "tags.rs", "TagId"),
        "vouchers": enum_variants(GAME / "vouchers.rs", "VoucherId"),
        "boss_blinds": enum_variants(GAME / "blinds.rs", "BossBlind"),
        "jokers": joker_table(),
    }


def compare(eng, ref):
    out = {}
    for cat in ref:
        e = {}
        for x in eng[cat]:
            e.setdefault(canonical(cat, x), []).append(x)
        reserved = sorted(k.split(":", 1)[1] for k in e if k.startswith("reserved:"))
        e = {k: v for k, v in e.items() if not k.startswith("reserved:")}
        r = {norm(x): x for x in ref[cat]}
        dup = sorted("/".join(v) for v in e.values() if len(v) > 1)
        out[cat] = {
            "engine_count": len(eng[cat]),
            "reference_count": len(ref[cat]),
            "engine_unique": len(e),
            "engine_reserved": reserved,
            "engine_only": sorted("/".join(e[k]) for k in e.keys() - r.keys()),
            "reference_only": sorted(r[k] for k in r.keys() - e.keys()),
            "engine_duplicates": dup,  # several engine ids for one card
        }
    return out


LEGENDARY = {"canio", "triboulet", "yorick", "chicot", "perkeo"}


def shop_pool(ref_jokers):
    """official jokers the shop can and cannot offer, and ids that double a card's odds"""
    out = subprocess.run(
        ["cargo", "run", "--release", "-q", "--example", "shop_pool_audit"],
        cwd=ROOT / "rust-engine", capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[-1]
    pool = out.split(",")
    by_card = {}
    for j in pool:
        by_card.setdefault(canonical("jokers", j), []).append(j)
    ref = {norm(r): r for r in ref_jokers}
    return {
        "shop_ids": len(pool),
        "official_in_shop": len(ref.keys() & by_card.keys()),
        # Legendary 只來自 The Soul，本來就不在商店；其餘才是「效果未實作」造成的缺口
        "legendary_not_in_shop_by_design": sorted(ref[k] for k in ref.keys() - by_card.keys() if k in LEGENDARY),
        "official_never_in_shop": sorted(ref[k] for k in ref.keys() - by_card.keys() if k not in LEGENDARY),
        "non_official_in_shop": sorted("/".join(v) for k, v in by_card.items() if k not in ref),
        "double_odds_in_shop": sorted("/".join(v) for v in by_card.values() if len(v) > 1),
        "invented_lookalike_notes": {k: v for k, v in INVENTED_LOOKALIKES["jokers"].items() if k in pool},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--shop", action="store_true", help="also report the shop's joker pool (needs cargo)")
    a = ap.parse_args()
    res = compare(engine(), reference())
    if a.shop:
        res["shop_pool"] = shop_pool(reference()["jokers"])
    if a.json:
        print(json.dumps(res, indent=2))
        return
    pool = res.pop("shop_pool", None)
    for cat, r in res.items():
        print(f"== {cat}: engine {r['engine_count']} ids ({r['engine_unique']} distinct cards"
              f" + {len(r['engine_reserved'])} placeholders), reference {r['reference_count']}")
        for k in ("engine_only", "reference_only", "engine_duplicates", "engine_reserved"):
            if r[k]:
                print(f"   {k} ({len(r[k])}): {', '.join(r[k])}")

    if pool:
        print(f"== shop pool: {pool['shop_ids']} ids, {pool['official_in_shop']} of the official jokers can appear")
        for k in ("official_never_in_shop", "non_official_in_shop", "double_odds_in_shop"):
            print(f"   {k} ({len(pool[k])}): {', '.join(pool[k])}")
        for j, note in pool["invented_lookalike_notes"].items():
            print(f"   {j}: {note}")
    print("\nName-level check only: an id that maps to a real card may still have a wrong effect "
          "(see docs/FIDELITY_AUDIT.md).")


if __name__ == "__main__":
    main()
