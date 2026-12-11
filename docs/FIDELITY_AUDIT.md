# Fidelity audit: engine vs. the real game

Date: 2026-12-11. Engine at the commit that added this file.

The engine re-implements Balatro's rules. A win in the simulator only means something if the simulator plays like the real game, so this file records where the two are known to differ. It is a **code-level** audit against the reference data in `data/*.json` (counts, names and effect texts taken from the game); it has **not** yet been checked against the live game (see the last section).

**Bottom line: the engine currently plays a different game from Balatro.** Every win rate measured on it — including the ones in this repository — describes this simulator, not the real game.

Two passes so far:
1. Content lists by name (`scripts/fidelity_audit.py`).
2. A second review that also read the effect implementations: all 28 bosses, and the joker ids that share a name with a real card. It found invented effects behind real-looking names and seven wrong boss effects. The effects of the other jokers have **not** been checked one by one yet.

Re-run it any time:

```bash
python scripts/fidelity_audit.py          # content lists: engine vs. data/*.json
python scripts/fidelity_audit.py --shop   # plus the shop's joker pool (builds a small Rust example)
```

## Summary

| Area | Real game | Engine | Status |
|------|-----------|--------|--------|
| Jokers | 150 | 164 ids = all 150 + **9 invented cards** (6 of them reuse or resemble a real card's name) + 5 empty placeholders | ✗ |
| Jokers the shop can offer | 150 | 110 official jokers + **6 invented ones** | ✗ |
| Joker effects | — | not yet checked card by card | ? |
| Vouchers | 32 (16 base → 16 upgrades) | 36 (18 chains; two chains wrong, four vouchers do not exist) | ✗ |
| Boss blinds | 28 (23 + 5 showdown) | 27; The Tooth and The Water missing; **at least 7 effects wrong**, one invented boss | ✗ |
| Tags | 24 | 25 (`CelestialTag` does not exist) | ✗ |
| Decks | 15 | 16 (`Standard` does not exist; it is the Red Deck without its +1 discard) | ✗ (fixed for training: use `--deck red`) |
| Stakes | 8 | 8 | ✓ |
| Consumables | 22 tarot + 12 planet + 18 spectral = 52 | 52 | ✓ (counts) |
| Poker hands | 13 | 13 | ✓ |

## Details

### Jokers

Every official joker has an engine id. On top of that:

- **Invented cards that look like real ones** (the engine's own comments show a different effect). Four of them can be bought in the shop, next to the real card:

  | Engine id | Engine effect | Real card |
  |-----------|---------------|-----------|
  | `Even_Steven` | X2 Mult if all scoring cards are even | Even Steven (`EvenSteven`): even cards give +4 Mult |
  | `Odd_Todd_2` | X2 Mult if all scoring cards are odd | Odd Todd (`OddTodd`): odd cards give +31 Chips |
  | `Caino` | gains X0.1 Mult per face card destroyed | Canio (`Canio`): gains X1 |
  | `Trousers` | +4 Mult if the hand has Two Pair | Spare Trousers (`Spare_Trousers`): gains +2 Mult per Two Pair |
  | `SquareJoker` (not in shop) | +4 Mult per card when the deck has exactly 52 cards | Square Joker (`Square`) |
  | `Golden_Ticket` (not in shop) | Gold cards give +$3 at round end (the Gold enhancement's own effect) | Golden Ticket (`Ticket`) |

  In the first version of this report these pairs were wrongly listed as aliases ("two ids for one card", "double odds"). They are different cards.
- **Invented cards** with no real counterpart: `Courier`, `Opal` (both in the shop), `SteakJoker`.
- **Placeholders** (marked "Reserved", no effect, never offered): `BluePrint`, `Perkeo_2`, `Stuntman_2`, `Rough_Gem_2`, `Cloud9`. Harmless apart from the observation slots they take.
- **Shop pool** (`JokerId::all_shop_eligible`): 116 ids = 110 of the 150 official jokers + the 6 invented ones above.
- **Never offered by the shop** (40): 8 Ball, Blackboard, Bootstraps, Burglar, Business Card, Card Sharp, Certificate, Chaos the Clown, Cloud 9, Credit Card, Delayed Gratification, Diet Cola, Drunkard, Egg, Fortune Teller, Gift Card, Golden Ticket, Hallucination, Hiker, Invisible Joker, Juggler, Luchador, Marble Joker, Midas Mask, Mime, Reserved Parking, Riff-Raff, Rocket, Runner, Satellite, Séance, Showman, Space Joker, Steel Joker, Supernova, Throwback, To the Moon, Troubadour, Turtle Bean, Vagabond.
  The shop filter keeps only jokers whose effect is defined in `joker_def.rs` (`has_implemented_effect`). Some of these 40 do have rules elsewhere (for example Drunkard, Burglar, Troubadour and Rocket in `service/step.rs`), so for them the filter is too strict rather than the effect missing. Each needs checking.
- **Packs use a different pool**: Buffoon packs draw from `JokerId::by_rarity`, which only drops five reserved ids. Packs can therefore contain jokers the shop never offers, including ones whose effect is not implemented.
- **Effects of the official jokers**: not audited yet. Given the invented look-alikes above, wrong effects behind correct names are likely.

### Vouchers

The engine's upgrade chains differ from the game's:

| Real game | Engine |
|-----------|--------|
| Telescope → Observatory | Telescope → `Nadir`, and Observatory → `ObservatoryPlus` as a separate chain |
| Blank → Antimatter | Blank → `BlankPlus`, and Antimatter → `Antimatter_Plus` as a separate chain |
| Grabber → Nacho Tong | Grabber → `GrabberPlus` (same card, different name) |
| Wasteful → Recyclomancy | Wasteful → `WastefulPlus` (same card, different name) |

`Nadir`, `BlankPlus`, `ObservatoryPlus` and `Antimatter_Plus` do not exist in the game.

### Boss blinds

Missing: **The Tooth** (lose $1 per card played) and **The Water** (start with 0 discards).

Wrong effects (engine comment vs. the game's effect text in `data/blinds.json`):

| Boss | Engine | Real game |
|------|--------|-----------|
| The Ox | lose $1 when playing a certain hand | playing your most-played hand sets money to $0 |
| The Head (`TheHead`) | hearts only playable in the first hand | all Heart cards are debuffed — this is what the engine's `TheHeart` does |
| The Fish | face-down cards shuffled at the start | cards drawn face down after each hand played |
| Crimson Heart | one fewer hand | one random Joker disabled every hand |
| Cerulean Bell | forced to use a consumable at the start | one card is always forced to be selected |
| Amber Acorn | consumables cannot be used | flips and shuffles all Jokers |
| Verdant Leaf | all cards face down at the start of the round | all cards debuffed until a Joker is sold |
| The Serpent | draw 3, discard 3 after each play | after a play or discard, always draw 3 cards |

So `TheHeart` is the real The Head, and the engine's `TheHead` is an invented boss. The suit bosses are named by suit: `TheDiamond` is The Window, `TheSpade` is The Goad.

### Decks and tags

- `DeckType::Standard` is not a deck in the game. It was the default for every run until `--deck` was added; the game's default run uses the Red Deck (+1 discard per round). Train and evaluate with `--deck red --stake white` (see `docs/EVALUATION.md`).
- `TagId::CelestialTag` does not exist in the game.

## What this means for results

- Strategies that depend on the 40 jokers the shop never offers cannot be learned, and the agent can learn strategies around invented jokers (for example `Even_Steven`'s X2) that do not exist in the real game.
- Several bosses play differently (Crimson Heart, Amber Acorn, Verdant Leaf, The Ox, ...), and two are missing, so both the difficulty and the right play differ from the real game.

So simulator win rates say little about the real game until these are fixed — not even whether they are too high or too low.

## Suggested fixes, in order

1. **Shop and pack pools** (no change to the observation size; largest effect on play): take the invented jokers out of the shop and packs, use one eligibility rule for both, then go through the 40 never-offered jokers: enable the ones implemented elsewhere, implement the rest.
2. **Boss effects**: fix the seven wrong ones, swap `TheHeart` / `TheHead`, add The Tooth and The Water.
3. **One versioned release** for everything that changes the number of ids, because the observation size changes and existing checkpoints stop working: correct the voucher chains, remove the invented vouchers, tag, deck, jokers and placeholders, and check every joker's effect against the game.
4. **Live parity** with BalatroBot (below), starting with scoring.

## Checking against the live game (not done yet)

[BalatroBot](https://github.com/coder/balatrobot) is a Balatro mod that exposes the running game's state and actions over a JSON-RPC API. Two levels of checking are possible with it:

1. **Scoring parity**: play hands in the real game and compare the game's score with the engine's scoring for the same cards, jokers, enhancements and hand levels. This needs a small mapping from BalatroBot's card and joker keys to engine ids and a Python binding for the engine's scoring function.
2. **Step parity**: load each real game state into the engine, apply the same action and compare the next state. This also needs a state-import API in the engine, because the game's random number generator differs from the engine's.

Both need a copy of the game, so they are left for whoever runs them; record the results here.
